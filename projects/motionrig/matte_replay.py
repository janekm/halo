"""Prepare two-action Rocketbox and Quaternius inputs and fixed PIS controls."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from .compare_pis import refine_pis
from .rig_import import align_rig
from .rignet_mesh import geometry_hash
from .rignet_topology import digest, journal, run
from .rocketbox import load_surface


def prepare(job):
    data, rigs, out, group, name, row = job
    torch.set_num_threads(1)
    path = data / group / "holdout" / name
    generated = rigs / "42" / row["file"]
    bare = data / group / "bare" / (name + ".glb")
    if (
        row["file"] != group + "/" + name + ".glb" or row["seed"] != 42 or not row["postprocess"]
        or row["supplied_skeleton"] or digest(generated) != row["output_sha256"] or digest(bare) != row["sha256"]
    ):
        raise ValueError("Unexpected bare mesh or generated rig")
    with np.load(path / "reference.npz") as values:
        source = dict(values)
    x, f = source["vertices"].astype(float), source["faces"]
    raw, tree = align_rig(generated, x)
    seed = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
    torch.manual_seed(seed)
    np.random.seed(seed)
    pis = refine_pis(x, f, tree, raw, "cpu", weld=True)
    arrays = {}
    for key, skin in (("raw", raw), ("pis", pis)):
        arrays[key + "_parents"] = tree
        for field in ("indices", "weights", "pivots"):
            arrays[key + "_" + field] = getattr(skin, field)
    frozen = out / (name + ".npz")
    np.savez_compressed(frozen, **arrays)
    actions = []
    for take in (0, 1 if group == "animals" else 2):
        with np.load(path / f"transfer{take}.npz") as clip:
            actions.append(load_surface(source, clip))
    if np.allclose(*actions) or not np.isfinite(actions).all():
        raise ValueError("Expected distinct finite actions")
    ref = out / "reference" / (name + ".npz")
    np.savez_compressed(ref, **source, surfaces=np.stack(actions))
    return {
        "model": name, "pack": group, "positions": geometry_hash(x), "input": row["sha256"], "seed": row["seed"],
        "prediction": row["output_sha256"], "frozen": digest(frozen), "reference": digest(ref),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "rigs", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    registry = journal(args.rigs / "records.jsonl", "file")
    jobs = []
    for pack, expected in (("animals", 18), ("rocket", 8)):
        actors = sorted(p.parent.name for p in (args.data / pack / "holdout").glob("*/reference.npz"))
        if len(actors) != expected:
            raise ValueError("Incomplete held-out actor set")
        for name in actors:
            row = registry[pack + "/" + name + ".glb"]
            jobs.append((args.data, args.rigs, args.output, pack, name, row))
    (args.output / "reference").mkdir(parents=True)
    run(args.workers, jobs, prepare, args.output / "freeze.jsonl")


if __name__ == "__main__":
    main()
