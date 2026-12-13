"""Transfer the frozen RigNet prior to bare Quaternius meshes and native animation."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from .capture_fit import fit_capture
from .eval_video_fit import _surface
from .film_transfer import grouped_report
from .prior_study import METHODS, PAIRS, freeze_one
from .rignet_capture import evaluation_mass, geometry, markers
from .rignet_mesh import geometry_hash
from .rignet_topology import digest, journal, run, unpack
from .schema import REST_HEIGHT


def freeze(job):
    previous, rigs, models, dest, entry, attempt, settings = job
    uid = entry["model"]
    path = previous / (uid + ".npz")
    if digest(path) != entry["input"] or attempt.get("output_sha256") != entry["rig"]:
        raise ValueError("Earlier inputs have changed")
    # No reference, action panels or pose measurements are loaded here.
    with np.load(path) as data:
        x, f = data["x"], data["f"]
    row = {**entry, "positions": geometry_hash(x)}
    result = freeze_one((uid, x, f, row, rigs, attempt, models, settings, dest, 42))
    return {**result, "reference": row["reference"], "positions": row["positions"]}


def deformation(y, target, mass, *, samples=31):
    """Motion at fixed authored sample times. Never difference across actions."""
    if (
        target.shape != y.shape or y.ndim != 3 or y.shape[0] != samples or y.shape[2] != 3
        or len(mass) != y.shape[1] or not np.isfinite(y).all() or not np.isfinite(target).all()
    ):
        raise ValueError("Expected one finite native action per prediction")
    velocity = np.diff(y, axis=0)
    truth = np.diff(target, axis=0)

    def mean(a):
        return float((np.linalg.norm(a, axis=2) @ mass).mean())

    return {
        "hidden_error": mean(y - target), "velocity_error": mean(velocity - truth),
        "travel": mean(velocity), "reference_travel": mean(truth),
    }


def evaluate(job):
    source, folder, row = job
    if "failure" in row:
        return row
    uid = row["model"]
    path = source / "reference" / (uid + ".npz")
    frozen = folder / (uid + ".npz")
    if digest(path) != row["reference"] or digest(frozen) != row["frozen"]:
        raise ValueError("Prediction or reference changed after freezing")
    with np.load(path) as data:
        x, f, j, p, target = (data[k] for k in ("vertices", "faces", "pivots", "parents", "surfaces"))
    x = x.astype(float)
    if geometry_hash(x) != row["positions"] or target.shape != (2, 31, len(x), 3):
        raise ValueError("Unexpected target motion or topology")
    length = float(np.ptp(x, axis=0).max())
    _, query = markers(x)
    mass = evaluation_mass(x, f, np.empty(0, int), query) / length
    step = length / 1024.
    obs = np.rint(target[:, :, query].astype(float) / step) * step
    scores = [{}, {}]
    with np.load(frozen) as data:
        for name in METHODS:
            tree, bind = unpack(data, name)
            scale = REST_HEIGHT / length
            measures = geometry(bind.pivots * scale, tree, j * scale, p)
            for i, panel in enumerate(obs):
                pose = fit_capture(x, tree, bind, query, panel)
                result = deformation(_surface(x, tree, pose), target[i], mass)
                scores[i][name] = {**measures, **result}
    return {**row, "query": len(query), "unseen": int((mass > 0).sum()), "scores": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "evaluate", "report"))
    for key in ("previous", "rigs", "models", "selection", "output", "data"):
        parser.add_argument("--" + key, type=Path, required=key == "output")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    dest = args.output
    if args.stage == "freeze":
        prev = journal(args.previous / "frozen.jsonl", "model")
        raw = journal(args.rigs / "records.jsonl", "file")
        settings = json.loads(args.selection.read_text())
        if (
            len(prev) != 24 or {uid + ".glb" for uid in prev} != set(raw)
            or digest(args.models / "training.jsonl") != settings["models"]
        ):
            raise ValueError("Missing mesh or model mismatch")
        dest.mkdir(parents=True)
        (dest / "selection.json").write_bytes(args.selection.read_bytes())
        jobs = (
            (args.previous, args.rigs, args.models, dest, entry, raw[uid + ".glb"], settings)
            for uid, entry in prev.items()
        )
        run(args.workers, jobs, freeze, dest / "freeze.jsonl")
    elif args.stage == "evaluate":
        entries = journal(dest / "freeze.jsonl", "model")
        jobs = ((args.data, dest, row) for row in entries.values())
        run(args.workers, jobs, evaluate, dest / "scores.jsonl")
    else:
        entries = journal(dest / "scores.jsonl", "model")
        frozen = journal(dest / "freeze.jsonl", "model")
        if len(entries) != 24 or entries.keys() != frozen.keys() or any(
            row.get("frozen") != frozen[k].get("frozen") or ("failure" not in row and len(row["scores"]) != 2)
            for k, row in entries.items()
        ):
            raise ValueError("Invalid score cohort")
        valid = [r for r in entries.values() if "scores" in r]
        summary = grouped_report(valid, PAIRS, [r for r in entries.values() if "failure" in r])
        (dest / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
