"""Fit one calibrated motion from a Glimmer proposal, raw rest mesh and filmstrip."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from .branch_search import search_branches
from .export_glb import export_prediction_to_glb
from .kinematics import topological_order
from .part_fit import PartTracks
from .schema import parse_prediction
from .skin_smoothing import smooth_skin
from .video_fit import condition_skin, film_masks, initialize_animation, refine_animation


def calibrate_skin(vertices, faces, parents, initial, masks, *, device, pose_steps=80, skin_steps=120, smooth=False):
    """Build a reusable skin from separate motion probes, keeping the predicted skeleton fixed."""
    order, valid = topological_order(parents)
    if not valid or not len(masks):
        raise ValueError("Expected a rooted skeleton and calibration clips")
    neutral = replace(
        initial,
        rotations=np.broadcast_to(np.eye(3), initial.rotations.shape).copy(),
        roots=np.broadcast_to(initial.pivots[order[0]], initial.roots.shape).copy(),
    )
    clips = []
    for mask in masks:
        if mask.dtype != np.bool_:
            raise ValueError("Expected boolean silhouette arrays")
        observations = PartTracks(np.full(len(faces), -1, dtype=int), np.where(mask, -1, -2))
        clips.append(
            refine_animation(
                vertices,
                faces,
                parents,
                neutral,
                None,
                device=device,
                fit_rig=False,
                parts=observations,
                part_weight=0,
                steps=pose_steps,
            )
        )
    # Each probe starts at rest. Fit the clips separately so temporal smoothing
    # never joins their endpoints. The weight loss is independent across frames.
    probes = replace(
        neutral,
        rotations=np.concatenate([clip.rotations[1:] for clip in clips]),
        roots=np.concatenate([clip.roots[1:] for clip in clips]),
    )
    skin = condition_skin(vertices, faces, parents, probes, device=device, steps=skin_steps)
    if smooth:
        # Only calibration motion may influence the reusable binding.
        skin = smooth_skin(vertices, faces, parents, skin, device=device)
    return neutral, replace(neutral, indices=skin.indices, weights=skin.weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True, help="NPZ with canonical Z-up vertices and triangle faces")
    observation = parser.add_mutually_exclusive_group(required=True)
    observation.add_argument("--film", type=Path, help="Calibrated front and side clay-render panels")
    observation.add_argument("--parts", type=Path, help="NPZ with face_parts and calibrated labels [2, 6, H, H]")
    parser.add_argument("--calibration", type=Path, help="NPZ with boolean masks [clips, 2, 6, H, H] starting at rest")
    parser.add_argument("--static-output", type=Path, help="Matched proximity skin GLB for calibration comparisons")
    parser.add_argument("--center-chains", action="store_true", help="Adjust descending chains on upright meshes")
    parser.add_argument(
        "--branch-search", action="store_true", help="Search large limb swings before continuous fitting"
    )
    parser.add_argument("--part-weight", type=float, default=4.0, help="Use zero for silhouette-only fitting")
    parser.add_argument("--proposal", type=Path, required=True, help="Raw Glimmer JSON completion")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--smooth-skin",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Optionally smooth rapid changes in bone weights over the surface for an animated export, off by default and separate from measured scores.",
    )
    args = parser.parse_args()
    with np.load(args.mesh, allow_pickle=False) as mesh:
        vertices, faces = mesh["vertices"], mesh["faces"]
    prediction = parse_prediction(args.proposal.read_text())
    if prediction.parse_error or not prediction.motion or len(prediction.motion.keyframes) != 6:
        raise ValueError("Expected a valid MotionRig completion with six keyframes")
    initial = initialize_animation(vertices, prediction, section_faces=faces if args.center_chains else None)
    calibrated = None
    if args.static_output and (not args.calibration or args.static_output.resolve() == args.output.resolve()):
        parser.error("--static-output needs --calibration and a distinct path")
    if args.calibration:
        with np.load(args.calibration, allow_pickle=False) as data:
            initial, calibrated = calibrate_skin(
                vertices,
                faces,
                prediction.parents,
                initial,
                data["masks"],
                device=args.device,
                smooth=args.smooth_skin,
            )
    parts = None
    film = None
    if args.parts:
        with np.load(args.parts, allow_pickle=False) as data:
            parts = PartTracks(data["face_parts"], data["labels"])
    else:
        with Image.open(args.film) as image:
            film = image.convert("RGB")
    if args.branch_search:
        masks = parts.masks(len(faces), 6) if parts is not None else film_masks(film, 6)
        initial = search_branches(vertices, faces, prediction.parents, initial, masks)
    joint = refine_animation(
        vertices,
        faces,
        prediction.parents,
        initial,
        film,
        device=args.device,
        parts=parts,
        part_weight=args.part_weight,
        fit_rig=calibrated is None,
    )
    if calibrated is None:
        solved = condition_skin(vertices, faces, prediction.parents, joint, device=args.device)
        if args.smooth_skin:
            solved = smooth_skin(vertices, faces, prediction.parents, solved, device=args.device)
    else:
        # The motion starts at rest. Both exports use exactly the same rotations and root.
        joint.rotations[0] = np.eye(3)
        joint.roots[0] = calibrated.roots[0]
        if args.static_output:
            export_prediction_to_glb(vertices, faces, prediction, args.static_output, animation=joint)
        solved = replace(joint, weights=calibrated.weights, indices=calibrated.indices)
    export_prediction_to_glb(vertices, faces, prediction, args.output, animation=solved, smooth_seams=args.smooth_skin)


if __name__ == "__main__":
    main()
