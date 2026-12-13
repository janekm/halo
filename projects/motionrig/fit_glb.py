"""Fit one calibrated motion from a Glimmer proposal, raw rest mesh and filmstrip."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .export_glb import export_prediction_to_glb
from .schema import parse_prediction
from .video_fit import condition_skin, initialize_animation, refine_animation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True, help="NPZ with canonical Z-up vertices and triangle faces")
    parser.add_argument("--film", type=Path, required=True, help="Calibrated front and side clay-render panels")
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
    with Image.open(args.film) as image:
        joint = refine_animation(vertices, faces, prediction.parents, initial, image, device=args.device)
    solved = condition_skin(vertices, faces, prediction.parents, joint, device=args.device)
    export_prediction_to_glb(vertices, faces, prediction, args.output, animation=solved)


if __name__ == "__main__":
    main()
