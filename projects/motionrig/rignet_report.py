"""Paired RigNet summaries for frozen predictions. No fitting or model imports."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .rignet_data import SPLIT

ARMS = ("pis", "constant", "angular")
METRICS = ("edge_strain_mean", "edge_strain_p95", "arap_membrane", "log_area_change", "jacobian_anisotropy")
PRIMARY = METRICS[0]
TRAJECTORY = "trajectory_nrmte_vs_initializer"
AMPLITUDE = "motion_ratio_global"


def read_complete(rows_path: Path, frozen_path: Path):
    rows, frozen = ([json.loads(s) for s in file.read_text().splitlines()] for file in (rows_path, frozen_path))
    ids = [r["model"] for r in rows]
    digest = hashlib.sha256("\n".join("rignet/" + uid for uid in ids).encode()).hexdigest()
    if digest != SPLIT or len(ids) != 270 or len(set(ids)) != 270:
        raise ValueError("Expected the complete official test split in file order")
    for r, record in zip(rows, frozen, strict=True):
        p = r["pis"]
        if record != r["source"] or not (record["model"] == r["model"] == p["model"]):
            raise ValueError("Score does not match the frozen run")
        if p["initializer"] != "artist" or p["optimization"]["iterations"] != 500:
            raise ValueError("Expected the full artist PIS control")
        for arm in ARMS:
            if set(r[arm]["surface_final"]) != set(METRICS):
                raise ValueError("Incomplete surface scores")
            for group in ("motion", "bone_activity"):
                if r[arm][group].keys() != p[group].keys():
                    raise ValueError("Inconsistent metadata")
    return rows


def overview(x):
    x = np.asarray(x, dtype=float)
    if not len(x) or x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("All results must be nonempty finite vectors")
    return dict(zip(("mean", "p05", "median", "p95"), map(float, (x.mean(), *np.quantile(x, [.05, .5, .95]))), strict=True))


def reduction(before, after):
    """Positive means lower. Keep the upstream convention on vanishing denominators."""
    return np.divide(100 * (before - after), before, out=np.zeros_like(before, dtype=float), where=np.abs(before) > 1e-12)


def contrast(left, right, indices):
    """Left minus right, with the median taken *after* constructing each model's difference."""
    diff = left - right
    median = np.median(diff[indices], axis=1)
    return {
        **overview(diff),
        "median_ci95": np.quantile(median, [.025, .975]).tolist(),
        "positive": int((diff > 0).sum()),
        "negative": int((diff < 0).sum()),
        "tie": int((diff == 0).sum()),
    }


def decision(effect, nrmte, baseline_nrmte, amplitude):
    return bool(effect["median_ci95"][0] > 0 and nrmte <= baseline_nrmte and .95 <= amplitude <= 1.05)


def summarize(rows):
    n = len(rows)
    idx = np.random.default_rng(42).integers(n, size=(10000, n))
    gains = {arm: {} for arm in ARMS}
    motions = {}
    summary = {"count": n, "surface_initial": {}, "arms": {}, "paired": {}}
    for metric in METRICS:
        summary["surface_initial"][metric] = overview([r["pis"]["surface_initial"][metric] for r in rows])
    for arm in ARMS:
        results = {"surface_final": {}, "reductions_pct": {}}
        for metric in (*METRICS, "heldout_pis"):
            if metric == "heldout_pis":
                before = np.array([r["pis"]["heldout_pis_initial"] for r in rows])
                after = np.array([r[arm]["heldout_pis_final"] for r in rows])
            else:
                before = np.array([r["pis"]["surface_initial"][metric] for r in rows])
                after = np.array([r[arm]["surface_final"][metric] for r in rows])
            gain = reduction(before, after)
            gains[arm][metric] = gain
            if arm == "pis":
                # The upstream surface field is change, while its PIS field is reduction.
                reference = [
                    r["pis"]["heldout_pis_reduction_pct"] if metric == "heldout_pis"
                    else -r["pis"]["surface_relative_change_pct"][metric] for r in rows
                ]
                np.testing.assert_allclose(gain, reference, rtol=1e-7, atol=1e-8)
            results["surface_final"][metric] = overview(after)
            results["reductions_pct"][metric] = {
                **overview(gain), "improved": int((after < before).sum()),
                "aggregate_reduction": float(reduction(before.mean(), after.mean())),
            }
        for group in ("motion", "bone_activity"):
            results[group] = {k: overview([r[arm][group][k] for r in rows]) for k in rows[0][arm][group]}
        motions[arm] = {k: np.array([r[arm]["motion"][k] for r in rows]) for k in (TRAJECTORY, AMPLITUDE)}
        ratio = motions[arm][AMPLITUDE]
        results["count_amplitude_within_five_percent"] = int(((ratio >= .95) & (ratio <= 1.05)).sum())
        summary["arms"][arm] = results

    for arm, other in (("angular", "pis"), ("angular", "constant"), ("constant", "pis")):
        comparisons = {k: contrast(v, gains[other][k], idx) for k, v in gains[arm].items()}
        comparisons["nrmte_difference"] = contrast(motions[arm][TRAJECTORY], motions[other][TRAJECTORY], idx)
        summary["paired"][arm + "_minus_" + other] = comparisons
    paired = summary["paired"]["angular_minus_pis"][PRIMARY]
    summary["passes_declared_primary"] = decision(
        paired, np.median(motions["angular"][TRAJECTORY]), np.median(motions["pis"][TRAJECTORY]),
        np.median(motions["angular"][AMPLITUDE]),
    )
    summary["inputs_over_four_weights"] = [r["model"] for r in rows if r["source"]["input_max_influences"] > 4]
    summary["both_fits_cpu_seconds"] = overview([r["source"]["both_cpu_s"] for r in rows])
    summary["pis_optimization_seconds"] = overview([r["pis"]["runtime_seconds"] for r in rows])
    delta = gains["angular"][PRIMARY] - gains["pis"][PRIMARY]
    rank = np.argsort(delta, kind="stable")
    summary["ordered_examples"] = {
        str(q): {"model": rows[j]["model"], "difference": float(delta[j])}
        for q in (0, .1, .5, .9, 1) for j in [rank[round(q * (n - 1))]]
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path)
    parser.add_argument("index", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = summarize(read_complete(args.rows, args.index))
    result["rows_sha256"] = hashlib.sha256(args.rows.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
