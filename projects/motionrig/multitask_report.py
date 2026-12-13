"""Audit the four-task full-mesh control, allowing a first-seed-only completion log."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .paired_report import paired_effect

TASKS = ("static_rig", "text_to_rig_anim", "video_to_rig_anim", "visual_refine")
METRICS = ("composite_score", "rig_score", "motion_score", "physics_score", "valid_tree", "valid_json")


def load_run(root, name):
    summary = json.loads((root / f"{name}.json").read_text())
    data = summary["records"]
    records = {(r["id"], r["seed"]): r for r in data}
    if len(records) != len(data) or len(data) != 288 or sorted(summary["seeds"]) != [42, 43, 44]:
        raise ValueError("Expected distinct rows for 96 tasks and three seeds")
    logs = [json.loads(x) for x in (root / f"{name}-predictions.jsonl").read_text().splitlines()]
    labels = {}
    seen = set()
    for row in logs:
        uid = row["id"]
        key = uid, row.get("seed", 42)
        if key in seen or records[key]["task_type"] != row["task_type"]:
            raise ValueError("Duplicate prediction or inconsistent task")
        np.testing.assert_allclose(row["composite_score"], records[key]["metrics"]["composite_score"], atol=1e-7)
        seen.add(key)
        label = (row["char_uuid"], row["task_type"])
        if labels.setdefault(uid, label) != label:
            raise ValueError("Mismatched character or task")
    if seen not in ({k for k in records if k[1] == 42}, set(records)):
        raise ValueError("Expected all first-seed completions or every completion")
    if Counter(t for _, t in labels.values()) != Counter(dict.fromkeys(TASKS, 24)):
        raise ValueError("Expected 24 items per task")
    if len({c for c, _ in labels.values()}) != 48:
        raise ValueError("Expected 48 distinct characters")
    if set(records) != {(uid, seed) for uid in labels for seed in (42, 43, 44)}:
        raise ValueError("Unmatched generation seeds")
    output = {}
    for (uid, seed), row in sorted(records.items()):
        if labels[uid][1] != row["task_type"]:
            raise ValueError("Task differs across seeds")
        output[uid, seed] = {
            "character": labels[uid][0], "seed": seed, "id": uid, "task": row["task_type"],
            **{k: row["metrics"][k] for k in METRICS},
        }
    np.testing.assert_allclose(
        np.mean([r["composite_score"] for r in output.values()]), summary["headline_composite_mean"], atol=1e-8
    )
    return labels, output, len(logs)


def report(root):
    labels, base, n_base = load_run(root, "base")
    sft_labels, sft, n_sft = load_run(root, "sft")
    if labels != sft_labels:
        raise ValueError("Different tasks or characters")
    results = {"raw_completion_counts": {"base": n_base, "sft": n_sft}, "paired": {}}
    for name in ("all", *TASKS):
        keys = [k for k in base if name == "all" or base[k]["task"] == name]
        results["paired"][name] = {
            m: paired_effect([(base[k]["character"], float(base[k][m]), float(sft[k][m])) for k in keys])
            for m in METRICS if all(a[k][m] is not None for k in keys for a in (base, sft))
        }
    results["records"] = {name: list(records.values()) for name, records in (("base", base), ("sft", sft))}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(report(args.models), indent=2, allow_nan=False) + "\n")
