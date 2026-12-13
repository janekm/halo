"""Compare calibrated strain objectives on the independent residual RigNet cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import torch

from .angular_skin import refine
from .rig_selection import LIMIT, POOL, SIZES, key
from .rig_stress import evaluate_sweep
from .rignet_data import indexed, load
from .rignet_study import assess, sha, tensors
from .rignet_topology import journal, run

logger = logging.getLogger(__name__)
FITS = ("constant", "angular", "area_constant", "balanced")
ARMS = ("pis", "pis_four", *FITS)


def cohort(names, test, bare):
    """Use every remaining independent member, after the other study's three partitions."""
    split = json.loads((bare / "separation.json").read_text())
    registered = journal(bare / "geometry.jsonl", "model")
    excluded = test + sorted(set(names) - set(test), key=int)[:8]
    if split["reserved"] != excluded or split["limit"] != LIMIT or split["screened"] != POOL:
        raise ValueError("Screening differs from registered cohort")
    avoid = {r["model"] for r in split["conflicts"]}
    selected = sorted(set(names) - set(excluded), key=key)[:POOL]
    accepted = [uid for uid in selected if uid not in avoid]
    count = sum(SIZES.values())
    if accepted[:count] != list(registered) or len(accepted) - count != 230:
        raise ValueError("Unexpected overlap or cohort size")
    return accepted[count:]


def sources(source, bare):
    with indexed(source) as (archive, files, test):
        for uid in cohort(files, test, bare):
            data = archive.read(files[uid])
            yield uid, hashlib.sha256(data).hexdigest(), load(data)


def freeze_one(args):
    folder, uid, digest, raw = args
    torch.set_num_threads(1)
    g = tensors(raw)
    v, f, j, p, w = (g[k] for k in ("verts", "faces", "joints", "parents", "weights"))
    results = {}
    for label in FITS:
        fitted = refine(
            v, f, j, p, w, geometry=label in ("angular", "balanced"), balance=label in ("area_constant", "balanced"),
        )
        if (
            (fitted < 0).any() or ((fitted > 0).sum(1) > 4).any()
            or not torch.allclose(fitted.sum(1), torch.ones(len(v)), atol=1e-5)
        ):
            raise ValueError("Invalid compact skin")
        results[label] = fitted.numpy()
    path = folder / (uid + ".npz")
    np.savez_compressed(path, **results)
    return {"model": uid, "asset": digest, "fitted": sha(path), "max_influences": int((w > 0).sum(1).max())}


def compact(dense):
    """A separate truncation diagnostic. Retain the full dense PIS result as the main comparator."""
    values, keys = dense.topk(min(4, dense.shape[1]), dim=1)
    return torch.zeros_like(dense).scatter(1, keys, values / values.sum(1, keepdim=True))


def score_one(args):
    folder, uid, asset, raw, entry = args
    torch.set_num_threads(1)
    file = folder / (uid + ".npz")
    if entry["asset"] != asset or sha(file) != entry["fitted"]:
        raise ValueError("Changed inputs after freeze")
    data = tensors(raw)
    with np.load(file) as f:
        fits = {k: f[k] for k in FITS}
    result, baseline, others = assess(uid, data, fits, torch.device("cpu"), compact=compact)
    fits.update({
        "artist": data["weights"].numpy(), "pis": baseline.detach().cpu().numpy(),
        "pis_four": compact(baseline).detach().cpu().numpy(),
    })
    sweep = evaluate_sweep(uid, raw, fits, methods=ARMS)
    return {"model": uid, "source": entry, "pis": result, **others, "sweep": sweep}


def evaluate(source, bare, folder, workers):
    frozen = journal(folder / "index.jsonl", "model")
    if len(frozen) != 230:
        raise ValueError("Incomplete freeze")
    tasks = ((folder, uid, asset, raw, frozen[uid]) for uid, asset, raw in sources(source, bare))
    run(workers, tasks, score_one, folder / "scores.jsonl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "evaluate"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--bare", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.stage == "freeze":
        args.output.mkdir(parents=True)
        jobs = ((args.output, *row) for row in sources(args.source, args.bare))
        run(args.workers, jobs, freeze_one, args.output / "index.jsonl")
    else:
        evaluate(args.source, args.bare, args.output, args.workers)


if __name__ == "__main__":
    main()
