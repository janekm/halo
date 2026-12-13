"""Paired effects with character-level resampling across matched generation seeds."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .schema import parse_prediction


def paired_effect(pairs, *, seed=8172):
    """Average over repeats per character before resampling independent characters."""
    grouped = defaultdict(list)
    for uid, first, second in pairs:
        grouped[uid].append([first, second])
    if not grouped:
        raise ValueError("No matched observations")
    means = np.array([np.mean(grouped[k], axis=0) for k in sorted(grouped)])
    if not np.isfinite(means).all():
        raise ValueError("Expected finite scores")
    delta = means[:, 1] - means[:, 0]
    rng = np.random.default_rng(seed)
    interval = np.quantile(rng.choice(delta, size=(10000, len(delta))).mean(1), [0.025, 0.975])
    return {
        "characters": len(means),
        "observations": len(pairs),
        "baseline": float(means[:, 0].mean()),
        "value": float(means[:, 1].mean()),
        "delta": float(delta.mean()),
        "bootstrap_95": interval.tolist(),
        "lower": int((delta < 0).sum()),
        "higher": int((delta > 0).sum()),
    }


def model_report(root):
    results = []
    for model in ("base", "sft"):
        summary = json.loads((root / f"{model}.json").read_text())
        raw = [json.loads(line) for line in (root / f"{model}-predictions.jsonl").read_text().splitlines()]
        scores = {(r["id"], r["seed"]): r["metrics"] for r in summary["records"]}
        predictions = {(r["id"], r["seed"]): r for r in raw}
        if (
            len(predictions) != len(raw)
            or len(scores) != len(summary["records"])
            or scores.keys() != predictions.keys()
        ):
            raise ValueError("Duplicate or missing predictions")
        table = {}
        for key, m in scores.items():
            row = predictions[key]
            if row["task_type"] != "video_to_rig_anim":
                raise ValueError("Expected only video tasks")
            pred = parse_prediction(row["raw_output"])
            poses = pred.keyframe_positions
            valid = bool(m["valid_tree"] and poses is not None and len(poses) == 6)
            frozen = valid and np.array_equal(poses[1:], poses[:-1])
            table[key] = {
                "character": row["char_uuid"],
                "score": m["composite_score"],
                "valid": float(valid),
                "frozen": float(frozen),
                "moving": float(valid and not frozen),
                "rig": m["rig_score"],
                "motion": m["motion_score"],
                "physics": m["physics_score"],
                "iou": m["silhouette_iou_mean"],
                "joint_error": m["motion_mpjpe"],
            }
        results.append(table)
    base, sft = results
    if base.keys() != sft.keys() or any(base[k]["character"] != sft[k]["character"] for k in base):
        raise ValueError("Unmatched base and SFT runs")
    ids = {v["character"] for v in base.values()}
    if len(ids) != 48 or any(
        sorted(k[1] for k, v in base.items() if v["character"] == uid) != [42, 43, 44] for uid in ids
    ):
        raise ValueError("Expected one prediction per character and seed")
    groups = {
        "all": sorted(base),
        "original": [k for k in base if k[0].startswith("test_")],
        "additional": [k for k in base if k[0].startswith("additional_")],
    }
    if len(groups["original"]) != 72 or len(groups["additional"]) != 72:
        raise ValueError("Expected equal original and additional groups")
    output = {}
    for name, keys in groups.items():
        output[name] = {}
        for metric in ("score", "rig", "motion", "physics", "valid", "frozen", "moving", "iou", "joint_error"):
            pairs = [
                (base[k]["character"], base[k][metric], sft[k][metric])
                for k in keys
                if base[k][metric] is not None and sft[k][metric] is not None
            ]
            output[name][metric] = paired_effect(pairs)
        output[name]["by_seed"] = {
            str(seed): paired_effect(
                [(base[k]["character"], base[k]["score"], sft[k]["score"]) for k in keys if k[1] == seed]
            )
            for seed in (42, 43, 44)
        }
    return output


def surface_report(base, sft, pis):
    output = {}
    for label, first, second, a, b in (
        ("post_training", base, sft, "joint_conditioned", "joint_conditioned"),
        ("pose_to_joint", sft, sft, "pose_only", "joint_conditioned"),
        ("weights_to_joint", sft, sft, "weights_only", "joint_conditioned"),
        ("pis_to_weights", pis, sft, "pis", "weights_only"),
        ("pis_to_joint", pis, sft, "pis", "joint_conditioned"),
    ):
        if not first:
            continue
        if len(first) != len(second):
            raise ValueError("Expected one report file per seed")
        pairs = []
        for x, y in zip(first, second, strict=True):
            left = {r["id"]: r for r in json.loads(x.read_text())}
            right = {r["id"]: r for r in json.loads(y.read_text())}
            expected = {k for k, v in right.items() if v["eligible"]} if a == "pis" else set(right)
            if set(left) != expected:
                raise ValueError("Incomplete surface results")
            pairs.extend((k, left[k][a], right[k][b]) for k in sorted(left) if a in left[k] and b in right[k])
        output[label] = {
            metric: paired_effect([(uid, x[metric], y[metric]) for uid, x, y in pairs])
            for metric in ("surface_error", "velocity_error", "strain_p95", "travel")
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--base", type=Path, nargs="+")
    parser.add_argument("--sft", type=Path, nargs="+")
    parser.add_argument("--pis", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {}
    if args.models:
        report["models"] = model_report(args.models)
    if args.sft:
        report["surfaces"] = surface_report(args.base, args.sft, args.pis)
    if not report:
        parser.error("Supply model or surface outputs")
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
