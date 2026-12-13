"""Paired all-model analysis of the motion-assisted RigNet study."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .rignet_data import SPLIT

METRICS = ("hidden_error", "j2j", "b2b", "slow_error", "fast_error", "velocity_error", "travel", "joints")
PAIRS = (
    ("raw", "final"), ("raw", "graph"), ("graph", "final"), ("raw", "fixed"), ("fixed", "pruned"),
    ("fixed", "final"), ("pruned", "discovered"), ("pruned", "matched"), ("matched", "final"),
)


def summarize(rows, *, pairs=PAIRS, candidate="final"):
    """One scalar per identity and arm. Identities with a shared fallback contribute zero paired effect."""
    data = [row.get("methods") for row in rows]
    if not any(data):
        raise ValueError("No usable predictions")
    methods = list(dict.fromkeys(arm for pair in pairs for arm in pair))
    truth = []
    for i, row in enumerate(rows):
        if "failure" in row:
            if data[i] or "rigid" not in row:
                raise ValueError("Generation failures require a common rigid fallback")
            data[i] = dict.fromkeys(methods, row["rigid"])
        if set(data[i]) != set(methods) or row["unseen"] < 1:
            raise ValueError("Missing arm or scoring vertices")
        travel = {m["reference_travel"] for m in data[i].values()}
        if len(travel) != 1:
            raise ValueError("The reference motion must be identical in each arm")
        truth.append(travel.pop())
    values = {m: np.array([[row[m][k] for k in METRICS] for row in data], dtype=float) for m in methods}
    if not np.isfinite(list(values.values())).all() or not np.isfinite(truth).all() or np.mean(truth) <= 0:
        raise ValueError("Expected finite measurements with a moving reference")
    draw = np.random.default_rng(20261213).integers(len(rows), size=(10000, len(rows)))
    result = {
        "models": len(rows), "reference_joints": float(np.mean([r["reference_joints"] for r in rows])),
        "reference_travel": float(np.mean(truth)), "methods": {}, "paired": {},
    }
    for method, matrix in values.items():
        result["methods"][method] = {
            k: {"mean": float(x.mean()), "median": float(np.median(x)), "p95": float(np.percentile(x, 95))}
            for k, x in zip(METRICS, matrix.T, strict=True)
        }
    for old, new in pairs:
        pair = {}
        for k, x in zip(METRICS, (values[new] - values[old]).T, strict=True):
            pair[k] = {
                "delta": float(x.mean()), "bootstrap_95": np.quantile(x[draw].mean(1), [.025, .975]).tolist(),
                "lower": int((x < 0).sum()), "equal": int((x == 0).sum()), "higher": int((x > 0).sum()),
            }
        result["paired"][old + "_to_" + new] = pair
    primary = result["paired"]["raw_to_" + candidate]
    ratio = result["methods"][candidate]["travel"]["mean"] / result["reference_travel"]
    result["travel_ratio"] = ratio
    result["passes_declared_primary"] = bool(
        all(primary[k]["bootstrap_95"][1] < 0 for k in ("hidden_error", "j2j"))
        and primary["b2b"]["delta"] <= 0 and .95 <= ratio <= 1.05
    )
    return result


def read_test(folder, *, marker_limit=192):
    def rows(path):
        return [json.loads(line) for line in (folder / path).read_text().splitlines()]

    scores, frozen = rows("scores/scores.jsonl"), rows("frozen/freeze.jsonl")
    inputs = rows("inputs/input.jsonl")
    order = "\n".join("rignet/" + r["model"] for r in scores)
    if len(scores) != 270 or hashlib.sha256(order.encode()).hexdigest() != SPLIT:
        raise ValueError("Require the complete official split")
    for r, f, source in zip(scores, frozen, inputs, strict=True):
        if (
            r["model"] != f["model"] or f.get("frozen") != r["frozen"] or r.get("failure") != f.get("failure")
            or any(f[k] != v for k, v in source.items()) or r["calibration"] != f["marker_count"]
            or not 0 < r["query"] <= 64 or not 0 < r["calibration"] <= marker_limit
            or ("failure" in r) == bool(r["frozen"])
        ):
            raise ValueError("Score does not match the frozen record")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    scores = read_test(args.test)
    valid = [row for row in scores if "failure" not in row]
    failures = {row["model"]: row["failure"] for row in scores if "failure" in row}
    result = {"failures": failures, "paired": summarize(valid)}
    if failures:
        result["including_failures"] = summarize(scores)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
