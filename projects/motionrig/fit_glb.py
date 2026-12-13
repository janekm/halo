"""Fit one calibrated motion from a Glimmer proposal, raw rest mesh and filmstrip."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .export_glb import export_prediction_to_glb
from .part_fit import PartTracks
from .schema import parse_prediction
from .video_fit import condition_skin, initialize_animation, refine_animation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True, help="NPZ with canonical Z-up vertices and triangle faces")
    observation = parser.add_mutually_exclusive_group(required=True)
    observation.add_argument("--film", type=Path, help="Calibrated front and side clay-render panels")
    observation.add_argument("--parts", type=Path, help="NPZ with face_parts and calibrated labels [2, 6, H, H]")
    parser.add_argument("--part-weight", type=float, default=4.0, help="Use zero for silhouette-only fitting")
    parser.add_argument("--proposal", type=Path, required=True, help="Raw Glimmer JSON completion")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    with np.load(args.mesh, allow_pickle=False) as mesh:
        vertices, faces = mesh["vertices"], mesh["faces"]
    prediction = parse_prediction(args.proposal.read_text())
    if prediction.parse_error or not prediction.motion or len(prediction.motion.keyframes) != 6:
        raise ValueError("Expected a valid MotionRig completion with six keyframes")
    initial = initialize_animation(vertices, prediction)
    parts = None
    film = None
    if args.parts:
        with np.load(args.parts, allow_pickle=False) as data:
            parts = PartTracks(data["face_parts"], data["labels"])
    else:
        with Image.open(args.film) as image:
            film = image.convert("RGB")
    joint = refine_animation(
        vertices, faces, prediction.parents, initial, film, device=args.device, parts=parts, part_weight=args.part_weight
    )
    solved = condition_skin(vertices, faces, prediction.parents, joint, device=args.device)
    export_prediction_to_glb(vertices, faces, prediction, args.output, animation=solved)


if __name__ == "__main__":
    main()
