"""Pool independent generations at the character level without refitting the validation settings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .prior_study import METHODS, PAIRS, registered
from .rignet_topology import digest, journal
from .topology_report import METRICS, summarize

SEEDS = (42, 43, 44)


def read(folder, index, seed):
    frozen = journal(folder / "freeze.jsonl", "model")
    scores = journal(folder / "scores.jsonl", "model")
    if not frozen.keys() == scores.keys() == index.keys():
        raise ValueError("Expected one row per mesh for every repeat")
    for uid, row in scores.items():
        prediction = frozen[uid]
        if (
            prediction.get("seed", 42) != seed or prediction["input"] != index[uid]["glb"]
            or prediction.get("frozen") != row.get("frozen") or row.get("failure") != prediction.get("failure")
            or ("failure" in row) == bool(row.get("frozen"))
        ):
            raise ValueError("Generation does not match scoring record")
    return scores


def aggregate(rows):
    if any(len({row[k] for row in rows}) != 1 for k in ("model", "reference_joints", "unseen")):
        raise ValueError("Mismatched identity or evaluation set")
    methods = [row["methods"] if "methods" in row else dict.fromkeys(METHODS, row["rigid"]) for row in rows]
    travel = {values["reference_travel"] for arms in methods for values in arms.values()}
    if len(travel) != 1 or any(set(arms) != set(METHODS) for arms in methods):
        raise ValueError("Changing target or missing comparison")
    result = {k: rows[0][k] for k in ("model", "reference_joints", "unseen")}
    result["methods"] = {
        k: {q: float(np.mean([arm[k][q] for arm in methods])) for q in (*METRICS, "reference_travel")}
        for k in METHODS
    }
    return result


def pool(index, paths):
    if len(paths) != 3 or len({digest(p / "selection.json") for p in paths}) != 1:
        raise ValueError("Require three seeds with identical validation settings")
    data = [read(p, index, seed) for p, seed in zip(paths, SEEDS, strict=True)]
    all_rows = []
    complete = []
    excluded = {}
    for uid in sorted(index):
        rows = [d[uid] for d in data]
        avg = aggregate(rows)
        all_rows.append(avg)
        failures = {s: r["failure"] for s, r in zip(SEEDS, rows, strict=True) if "failure" in r}
        if failures:
            excluded[uid] = failures
        else:
            complete.append(avg)
    return {
        "seeds": SEEDS, "failures": excluded, "all_attempts": summarize(all_rows, pairs=PAIRS),
        "all_three_valid": summarize(complete, pairs=PAIRS),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs=3, type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = pool(registered(args.index, "unseen"), args.inputs)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
