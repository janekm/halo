"""Character-level paired comparisons for two-way native-action tests."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .paired_report import paired_effect
from .rignet_topology import digest, journal

METRICS = ("hidden_error", "velocity_error", "j2j", "b2b")


def _comparison(rows, baseline, fitted):
    return {
        name: paired_effect(
            [
                (row["key"], 100 * scores[baseline][name], 100 * scores[fitted][name])
                for row in rows
                for scores in row["scores"]
            ],
            seed=42,
        )
        for name in METRICS
    }


def _summary(rows, methods):
    def arm(name):
        data = [scores[name] for row in rows for scores in row["scores"]]
        travel = np.mean([score["travel"] for score in data])
        reference = np.mean([score["reference_travel"] for score in data])
        if reference <= 0:
            raise ValueError("Reference actions do not move")
        return {
            **{metric: 100 * float(np.mean([score[metric] for score in data])) for metric in METRICS},
            "travel_percent": float(100 * travel / reference),
        }

    return {name: arm(name) for name in methods}


def _decoder(rows):
    result = {}
    for arm in ("base", "sft", "rest"):
        data = np.asarray([[pair[arm] for pair in row["direct_own_other"]] for row in rows]) * 100
        gap = (data[:, :, 1] - data[:, :, 0]).mean(1)
        result[arm] = {
            "surface": float(data[:, :, 0].mean()),
            "own_lower": int((gap > 1e-9).sum()),
            "other_lower": int((gap < -1e-9).sum()),
            "tied": int((np.abs(gap) <= 1e-9).sum()),
        }
    result["change"] = paired_effect(
        [(r["key"], a["base"][0] * 100, a["sft"][0] * 100) for r in rows for a in r["direct_own_other"]], seed=42
    )
    return result


def report(rows):
    if not rows or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Expected unique characters")
    policies = {"contracted" in b for r in rows for b in r["bindings"]}
    if len(policies) != 1:
        raise ValueError("Inconsistent short-bone policy")
    methods = sorted(rows[0]["scores"][0])
    for row in rows:
        if any(len(row[k]) != 2 for k in ("scores", "bindings", "direct_own_other")):
            raise ValueError("Each character requires two directions")
        for scores in row["scores"]:
            if sorted(scores) != methods or not np.isfinite([x for a in scores.values() for x in a.values()]).all():
                raise ValueError("Missing methods or invalid scores")
    families = sorted({r["family"] for r in rows})
    subsets = {name: [r for r in rows if r["family"] == name] for name in families}
    common = [r for r in rows if all(not (b["failures"].keys() & {"base", "sft"}) for b in r["bindings"])]
    full = _summary(rows, methods)
    primary = _comparison(rows, "base_fit", "sft_fit")
    conditional = _comparison(common, "base_fit", "sft_fit") if common else None
    passed = bool(
        primary["hidden_error"]["bootstrap_95"][1] < 0
        and conditional
        and conditional["hidden_error"]["delta"] < 0
        and 90 <= full["sft_fit"]["travel_percent"] <= 110
    )
    other = [r for r in rows if r["family"] != "cutemonsters"]
    contrasts = {
        f"{b}_minus_{a}": _comparison(rows, a, b)
        for b, controls in (
            ("sft_fit", ("sft", "sft_paint", "sft_smooth", "sft_still_fit", "token_fit")),
            ("base_fit", ("base", "base_paint", "base_smooth", "base_still_fit")),
            ("token_fit", ("token", "token_paint", "token_smooth")),
        )
        for a in controls
    }
    result = {
        "subjects": len(rows),
        "directions": len(rows) * 2,
        "fallbacks_by_direction": dict(Counter(k for r in rows for b in r["bindings"] for k in b["failures"])),
        "failures": [
            {"key": r["key"], "direction": k, "errors": b["failures"]}
            for r in rows
            for k, b in enumerate(r["bindings"])
            if b["failures"]
        ],
        "full": full,
        "primary": primary,
        "common_both_actions": conditional,
        "primary_pass": passed,
        "ordered_pass": passed
        and all(
            contrasts["sft_fit_minus_sft_" + mode]["hidden_error"]["bootstrap_95"][1] < 0
            for mode in ("paint", "smooth")
        ),
        "other_contrasts": contrasts,
        "direct": _decoder(rows),
        "pack_counts": {k: len(v) for k, v in subsets.items()},
        "by_pack": {name: _summary(pack, methods) for name, pack in subsets.items()},
        "other_packs": _summary(other, methods) if other else None,
        "equal_pack": paired_effect(
            [
                (r["family"], a["base_fit"]["hidden_error"] * 100, a["sft_fit"]["hidden_error"] * 100)
                for r in rows
                for a in r["scores"]
            ],
            seed=42,
        ),
    }
    if True in policies:
        result["contracted_directions"] = dict(
            Counter(key for row in rows for b in row["bindings"] for key in b["contracted"])
        )
        result["sensitivity"] = result.pop("primary")
        del result["primary_pass"], result["ordered_pass"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory
    seal = json.loads((root / "seal.json").read_text())
    if digest(root / "freeze.jsonl") != seal["bindings"]:
        raise ValueError("Binding journal changed")
    frozen = journal(root / "freeze.jsonl", "key")
    scores = journal(root / "scores.jsonl", "key")
    if frozen.keys() != scores.keys() or any(
        scores[k][name] != value for k, row in frozen.items() for name, value in row.items()
    ):
        raise ValueError("Scores do not match frozen population")
    result = report(list(scores.values()))
    result["hashes"] = {**seal, "scores": digest(root / "scores.jsonl")}
    (root / "paired.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
