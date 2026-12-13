"""Decompose matched model performance into rest geometry and observed movement."""

import argparse
import json
from pathlib import Path

import numpy as np
from datasets import load_from_disk

from .paired_report import model_report, paired_effect
from .schema import REST_HEIGHT, parse_prediction


def displacement_errors(rest, poses, reference_rest, reference_poses, height):
    """Measure motion independently of bind offsets, including a no-motion reference."""
    if height <= 0 or len(poses) != len(reference_poses) or len(poses) < 2:
        raise ValueError("Expected positive height and synchronized poses")
    distance = np.linalg.norm(reference_rest[:, None, :] - rest[None, :, :], axis=-1)
    match = distance.argmin(axis=1)
    delta = np.diff(poses[:, match], axis=0)
    target = np.diff(reference_poses, axis=0)
    # Remove the frame-wise centroid displacement to isolate non-translational motion.
    error = delta - target
    centered = error - error.mean(axis=1, keepdims=True)
    relative_target = target - target.mean(axis=1, keepdims=True)

    def magnitude(x):
        return float(np.linalg.norm(x, axis=-1).mean() / height)

    return {
        "step_error": magnitude(error),
        "centered_step_error": magnitude(centered),
        "stationary_step_error": magnitude(target),
        "stationary_centered_step_error": magnitude(relative_target),
        "travel": magnitude(delta),
        "unique_match_fraction": len(np.unique(match)) / len(match),
    }


def audit(folder, dataset):
    report = model_report(folder)["all"]
    metadata = {r["id"]: json.loads(r["eval_meta"]) for r in dataset}
    values = []
    for name in ("base", "sft"):
        scores = json.loads((folder / f"{name}.json").read_text())["records"]
        measures = {(r["id"], r["seed"]): r["metrics"] for r in scores}
        if set(metadata) != {k[0] for k in measures}:
            raise ValueError("Dataset does not match the evaluated IDs")
        rows = {}
        for line in (folder / f"{name}-predictions.jsonl").read_text().splitlines():
            row = json.loads(line)
            key = row["id"], row["seed"]
            m = measures[key]
            meta = metadata[key[0]]
            if not m["valid_tree"] or m["num_keyframes"] != 6:
                continue
            pred = parse_prediction(row["raw_output"])
            motion = displacement_errors(
                pred.rest_positions,
                pred.keyframe_positions,
                np.asarray(meta["gt_rest_joints"]),
                np.asarray(meta["gt_keyframes"]),
                float(meta.get("char_height_box", REST_HEIGHT)),
            )
            rows[key] = {**motion, **{k: m[k] for k in ("cd_j2j", "cd_b2b", "bone_length_drift", "num_joints")}}
        values.append(rows)
    left, right = values
    common = sorted(left.keys() & right.keys())
    if not common:
        raise ValueError("No paired six-frame outputs")
    report["paired_valid"] = {
        metric: paired_effect([(key[0], left[key][metric], right[key][metric]) for key in common])
        for metric in left[common[0]]
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.models, load_from_disk(str(args.dataset)))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
