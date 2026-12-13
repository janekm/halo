"""Evaluate mesh motion from a rest mesh, generated rig and calibrated filmstrip."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk

from .export_glb import export_prediction_to_glb
from .kinematics import compute_bone_transforms, skin_vertices_lbs, skin_vertices_sparse_csr, topological_order
from .motion_skinning import bind_translations
from .schema import parse_prediction
from .video_fit import condition_skin, initialize_animation, refine_animation

logger = logging.getLogger(__name__)


def _reference(mesh, meta):
    poses = np.asarray(meta["gt_keyframes"])
    return np.stack(
        [
            skin_vertices_sparse_csr(
                mesh["vertices"],
                mesh["sw_row"],
                mesh["sw_col"],
                mesh["sw_val"],
                *compute_bone_transforms(mesh["joints"], pose, mesh["parents"]),
            )
            for pose in poses
        ]
    )


def _surface(vertices, parents, animation):
    translations = bind_translations(animation.pivots, parents, animation.rotations, animation.roots)
    return np.stack(
        [
            skin_vertices_lbs(vertices, animation.indices, animation.weights, rotation, translation)
            for rotation, translation in zip(animation.rotations, translations, strict=True)
        ]
    )


def _measure(vertices, faces, target, predicted):
    # Weight by rest area so seams and local tessellation density do not dominate.
    a, b, c = vertices[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=-1)
    mass = np.bincount(faces.ravel(), weights=np.repeat(area, 3), minlength=len(vertices))
    mass /= mass.sum()
    height = float(np.ptp(vertices[:, 2]))
    distance = np.linalg.norm(predicted - target, axis=-1) / height
    velocity = np.diff(predicted, axis=0)
    target_velocity = np.diff(target, axis=0)
    edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    u, v = edges.T
    rest = np.linalg.norm(vertices[u] - vertices[v], axis=-1)
    posed = np.linalg.norm(predicted[:, u] - predicted[:, v], axis=-1)
    strain = np.abs(posed[:, rest > 1e-4] / rest[rest > 1e-4] - 1)
    _, first, remap = np.unique(vertices, axis=0, return_index=True, return_inverse=True)
    gap = np.linalg.norm(predicted - predicted[:, first[remap.reshape(-1)]], axis=-1)
    return {
        "seam_max": float(gap.max() / height),
        "surface_error": float((distance @ mass).mean()),
        "velocity_error": float((np.linalg.norm(velocity - target_velocity, axis=-1) @ mass).mean() / height),
        "travel": float((np.linalg.norm(velocity, axis=-1) @ mass).mean() / height),
        "strain_p95": float(np.percentile(strain, 95)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Saved Arrow test split")
    parser.add_argument("--meshes", type=Path, required=True, help="Full rest geometry with reference rig for scoring")
    parser.add_argument("--predictions", type=Path, required=True, help="First seed JSONL from eval_motionrig")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(2)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.output.mkdir(exist_ok=True, parents=True)
    predictions = {
        r["id"]: r["raw_output"]
        for r in map(json.loads, args.predictions.read_text().splitlines())
        if r.get("seed", 42) == args.seed
    }
    records = []
    for row in load_from_disk(str(args.dataset)):
        if row["task_type"] != "video_to_rig_anim":
            continue
        uid = row["char_uuid"]
        with np.load(args.meshes / f"{uid}.npz", allow_pickle=False) as archive:
            mesh = dict(archive)
        vertices, faces = mesh["vertices"], mesh["faces"]
        prediction = parse_prediction(predictions[row["id"]])
        eligible = bool(
            not prediction.parse_error
            and prediction.motion
            and len(prediction.motion.keyframes) == 6
            and topological_order(prediction.parents)[1]
            and np.all(np.diff([k.t for k in prediction.motion.keyframes]) > 0)
        )
        variants = {}
        if eligible:
            initial = initialize_animation(vertices, prediction)
            variants["proposal"] = initial
            for method in ("pose_only", "joint_fit"):
                variants[method] = refine_animation(
                    vertices,
                    faces,
                    prediction.parents,
                    initial,
                    row["images"][1],
                    device=args.device,
                    fit_rig=method == "joint_fit",
                )
            for method, start in (("weights_only", "pose_only"), ("joint_conditioned", "joint_fit")):
                variants[method] = condition_skin(
                    vertices, faces, prediction.parents, variants[start], device=args.device
                )
        # Scoring-only reference data enters after solving every variant.
        target = _reference(mesh, json.loads(row["eval_meta"]))
        record = {"id": row["id"], "source_motion": row["source_motion"], "eligible": eligible}
        record["rest"] = _measure(vertices, faces, target, np.broadcast_to(vertices, target.shape))
        record["reference"] = _measure(vertices, faces, target, target)
        for name, solution in variants.items():
            posed = _surface(vertices, prediction.parents, solution)
            record[name] = _measure(vertices, faces, target, posed)
            if args.export:
                export_prediction_to_glb(
                    vertices,
                    faces,
                    prediction,
                    args.output / f"{uid}-{name}.glb",
                    animation=solution,
                )
        records.append(record)
        logger.info("%s %s", uid, {k: round(record[k]["surface_error"], 4) for k in variants})
        (args.output / "results.json").write_text(json.dumps(records, indent=2) + "\n")
    if not records:
        raise ValueError("No video inputs found")


if __name__ == "__main__":
    main()
