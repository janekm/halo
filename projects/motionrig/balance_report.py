"""Report all artist-weight controls and both pose distributions on the reserved split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .rignet_report import AMPLITUDE, METRICS, TRAJECTORY, contrast, overview, reduction

ARMS = ("pis", "pis_four", "constant", "angular", "area_constant", "balanced")


def complete(folder):
    frozen, results = [
        [json.loads(line) for line in (folder / f"{name}.jsonl").read_text().splitlines()]
        for name in ("index", "scores")
    ]
    if len(results) != 230 or len({row["model"] for row in results}) != 230:
        raise ValueError("Expected the complete reserved cohort")
    for anchor, row in zip(frozen, results, strict=True):
        if anchor != row["source"] or not (anchor["model"] == row["model"] == row["pis"]["model"]):
            raise ValueError("Mismatched frozen score")
        if row["pis"]["initializer"] != "artist" or set(row["sweep"]["methods"]) != {"artist", *ARMS}:
            raise ValueError("Missing control")
    return results


def summarize(rows):
    count = len(rows)
    draws = np.random.default_rng(42).integers(count, size=(10000, count))
    arms = {name: {} for name in ARMS}
    contrasts = {}
    for name in ARMS:
        measured = arms[name]
        measured["motion"] = {
            k: overview([r[name]["motion"][k] for r in rows]) for k in (AMPLITUDE, TRAJECTORY)
        }
        measured["sweep"] = {
            k: overview([r["sweep"]["methods"][name][k] for r in rows])
            for k in ("motion_ratio_rms", "trajectory_nrmte", "max_coincident_separation")
        }
        measured["gain_pct"] = {}

    def record(metric, initial, curves):
        base = np.array(initial)
        gain = {}
        for method, v in curves.items():
            gain[method] = reduction(base, np.array(v))
            arms[method]["gain_pct"][metric] = overview(gain[method])
        contrasts[metric] = {
            name: contrast(gain["balanced"], curve, draws) for name, curve in gain.items() if name != "balanced"
        }

    for k in METRICS:
        record(
            k, [r["pis"]["surface_initial"][k] for r in rows],
            {a: [r[a]["surface_final"][k] for r in rows] for a in ARMS},
        )
    record(
        "heldout_pis", [r["pis"]["heldout_pis_initial"] for r in rows],
        {a: [r[a]["heldout_pis_final"] for r in rows] for a in ARMS},
    )
    for k in ("mean_strain", "p95_strain", "area_weighted_strain"):
        record(
            k, [r["sweep"]["methods"]["artist"][k] for r in rows],
            {a: [r["sweep"]["methods"][a][k] for r in rows] for a in ARMS},
        )
    checks = {
        f"{metric}_vs_{baseline}": contrasts[metric][baseline]["median_ci95"][0] > 0
        for metric, baseline in (
            ("mean_strain", "pis"), ("area_weighted_strain", "pis"), ("area_weighted_strain", "angular"),
        )
    }
    for protocol, amp, error in (("motion", AMPLITUDE, TRAJECTORY), ("sweep", "motion_ratio_rms", "trajectory_nrmte")):
        ours, ref = (arms[k][protocol] for k in ("balanced", "pis"))
        checks[amp] = .95 <= ours[amp]["median"] <= 1.05
        checks[error] = ours[error]["median"] <= ref[error]["median"]
    return {
        "count": count, "methods": arms, "paired_minus_control_pp": contrasts,
        "checks": checks, "passes_declared": all(checks.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    result = summarize(complete(args.folder))
    (args.folder / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
