"""Validate the frozen artist controls and aggregate the independent stress sweep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .rignet_report import ARMS, contrast, overview, read_complete, reduction


def summarize(rows, audit):
    for row, check in zip(rows, audit, strict=True):
        if row["model"] != check["model"] or row["source"]["asset"] != check["asset"]:
            raise ValueError("Audit and original split are inconsistent")
        for arm, group in (("artist", "surface_initial"), ("pis", "surface_final")):
            np.testing.assert_allclose(
                check["edges"][arm]["valid"], row["pis"][group]["edge_strain_mean"], rtol=1e-5, atol=1.e-7,
            )
    n = len(rows)
    idx = np.random.default_rng(42).integers(n, size=(10000, n))
    repeated = np.array([r["sweep"]["repeated_vertices"] > 0 for r in audit])
    result = {
        "count": n,
        "rest_coincidences": int(repeated.sum()),
        "zero_edge_models": sum(r["edges"]["zero_edges"] > 0 for r in audit),
        "short_edge_models": sum(r["edges"]["short_edges"] > 0 for r in audit),
        "methods": {}, "change_pct_points": {},
    }
    intact = [i for i, r in enumerate(audit) if not r["edges"]["short_edges"]]
    result["intact_validity_rounded_below_one"] = sum(
        rows[i]["pis"]["surface_validity"]["valid_edge_fraction"] < 1 for i in intact
    )
    original = np.array([rows[i]["pis"]["surface_initial"]["edge_strain_mean"] for i in intact])
    gains = [
        reduction(original, np.array([rows[i][arm]["surface_final"]["edge_strain_mean"] for i in intact]))
        for arm in ("angular", "pis")
    ]
    result["intact_original_difference"] = {
        **overview(gains[0] - gains[1]), "count": len(intact), "positive": int(np.sum(gains[0] > gains[1])),
    }
    vectors = {
        arm: {
            key: np.array([r["sweep"]["methods"][arm][key] for r in audit])
            for key in audit[0]["sweep"]["methods"]["artist"]
        } for arm in ("artist", *ARMS)
    }
    for arm, scores in vectors.items():
        for metric in ("all_clamped", "all_clamped_p95"):
            scores[metric] = np.array([r["edges"][arm][metric] for r in audit])
        info = {key: overview(v) for key, v in scores.items()}
        if repeated.any():
            info["seam_on_repeated_only"] = overview(scores["max_coincident_separation"][repeated])
        result["methods"][arm] = info
    for metric in ("area_weighted_strain", "mean_strain", "p95_strain", "all_clamped", "all_clamped_p95"):
        gains = {arm: reduction(vectors["artist"][metric], vectors[arm][metric]) for arm in ARMS}
        result["change_pct_points"][metric] = {
            **{arm: overview(gain) for arm, gain in gains.items()},
            "angular_minus_pis": contrast(gains["angular"], gains["pis"], idx),
            "angular_minus_constant": contrast(gains["angular"], gains["constant"], idx),
        }
    for key in ("trajectory_nrmte", "max_coincident_separation"):
        result[key + "_angular_minus_pis"] = contrast(vectors["angular"][key], vectors["pis"][key], idx)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artist", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = read_complete(args.artist / "scores/rows.jsonl", args.artist / "frozen/index.jsonl")
    audit = [json.loads(line) for line in args.audit.read_text().splitlines()]
    args.output.write_text(json.dumps(summarize(rows, audit), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
