"""Matched static-rig and video controls on the existing 48-character split.

Use the same generated bare-mesh specialist rig for each initialization. The
cross-rig transfer targets are the language model's *predicted* surfaces. No
human joint names, shared topology or observed 3D trajectories are required.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk

from .capture_fit import fit_capture, surface_markers
from .eval_video_fit import _measure, _reference, _surface
from .kinematics import topological_order
from .paired_report import paired_effect
from .rig_import import align_rig
from .schema import parse_prediction
from .verifier import chamfer_b2b, chamfer_j2j
from .video_fit import condition_skin, initialize_animation, refine_animation

logger = logging.getLogger(__name__)
SEEDS = (42, 43, 44)


def transfer(vertices, skin, parents, text):
    """Fit the generated rig to 128 synthetic tracks from the model proposal."""
    pred = parse_prediction(text)
    if (
        pred.parse_error or not pred.motion or len(pred.motion.keyframes) != 6
        or not topological_order(pred.parents)[1] or np.any(np.diff([k.t for k in pred.motion.keyframes]) <= 0)
    ):
        return None
    ids = surface_markers(vertices, min(128, len(np.unique(vertices, axis=0))))
    initial = initialize_animation(vertices, pred)
    tracks = _surface(vertices, pred.parents, initial)[:, ids]
    return fit_capture(vertices, parents, skin, ids, tracks), pred


def solve(vertices, faces, film, rig, predictions, device):
    """The neutral fallback is included in the denominator, even when a prediction fails."""
    skin, parents = align_rig(rig, vertices)
    starts = {"neutral": skin}
    language_rigs = {}
    for model, text in predictions.items():
        proposal = transfer(vertices, skin, parents, text)
        if proposal is not None:
            starts[model], pred = proposal
            language_rigs[model] = (pred.rest_positions, pred.parents)
    variants = {}
    for label, initial in starts.items():
        variants[label + "_initial"] = initial
        for name, fit in (("_pose", False), ("_joint", True)):
            variants[label + name] = refine_animation(
                vertices, faces, parents, initial, film, device=device, fit_rig=fit,
            )
        variants[label + "_skin"] = condition_skin(vertices, faces, parents, variants[label + "_joint"], device=device)
    return parents, variants, language_rigs


def geometry(points, parents, mesh):
    def links(tree):
        return [(p, j) for j, p in enumerate(tree) if p >= 0]

    target = mesh["joints"]
    return {
        "joints": len(points),
        "j2j": chamfer_j2j(points, target),
        "b2b": chamfer_b2b(points, links(parents), target, links(mesh["parents"])),
    }


def evaluate(solution, mesh, meta):
    parents, variants, predictions = solution
    target = _reference(mesh, meta)
    record = {"generated": {k: geometry(v, p, mesh) for k, (v, p) in predictions.items()}}
    for name, pose in variants.items():
        surface = _surface(mesh["vertices"], parents, pose)
        record[name] = _measure(mesh["vertices"], mesh["faces"], target, surface)
        record[name].update(geometry(pose.pivots, parents, mesh))
    for model in ("sft", "base"):
        if model not in predictions:
            for stage in ("initial", "pose", "joint", "skin"):
                record[f"{model}_{stage}"] = record[f"neutral_{stage}"]
    return record


def summarize(rows):
    expected = {(r["id"], seed) for r in rows for seed in SEEDS}
    if len(rows) != 144 or {(r["id"], r["seed"]) for r in rows} != expected or len(expected) != len(rows):
        raise ValueError("Expected 48 distinct rows with three unique generation seeds each")
    groups = (
        ("neutral_pose", "neutral_joint"), ("neutral_pose", "neutral_skin"),
        ("neutral_pose", "base_pose"), ("neutral_pose", "sft_pose"),
        ("neutral_skin", "base_skin"), ("neutral_skin", "sft_skin"),
        ("base_skin", "sft_skin"), ("sft_pose", "sft_skin"),
    )
    summary = {}
    for a, b in groups:
        summary[a + "_to_" + b] = {
            key: paired_effect([(r["id"], r[a][key], r[b][key]) for r in rows]) for key in rows[0][a]
        }
    for model in ("base", "sft"):
        valid = [r for r in rows if model in r["generated"]]
        summary["specialist_vs_" + model] = {
            k: paired_effect([(r["id"], r["neutral_initial"][k], r["generated"][model][k]) for r in valid])
            for k in ("j2j", "b2b", "joints")
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("dataset", "meshes", "predictions", "rigs", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = {}
    for model in ("base", "sft"):
        lines = (args.predictions / f"{model}-predictions.jsonl").read_text().splitlines()
        inputs[model] = {(r["id"], r["seed"]): r["raw_output"] for r in map(json.loads, lines)}
        if len(inputs[model]) != len(lines):
            raise ValueError("Duplicate model prediction")
    records = []
    with (args.output / "rows.jsonl").open("x") as file:
        for row in load_from_disk(str(args.dataset)):
            uid = row["char_uuid"]
            with np.load(args.meshes / f"{uid}.npz", allow_pickle=False) as archive:
                vertices, faces = archive["vertices"], archive["faces"]
                for seed in SEEDS:
                    texts = {k: v[(row["id"], seed)] for k, v in inputs.items()}
                    solution = solve(
                        vertices, faces, row["images"][1], args.rigs / str(seed) / f"{uid}.glb", texts, args.device,
                    )
                    record = evaluate(solution, archive, json.loads(row["eval_meta"]))
                    record.update(id=row["id"], seed=seed)
                    file.write(json.dumps(record, allow_nan=False) + "\n")
                    file.flush()
                    records.append(record)
                    logger.info("scored %d %s %d", len(records), uid, seed)
    (args.output / "summary.json").write_text(json.dumps(summarize(records), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
