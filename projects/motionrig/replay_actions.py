"""Freeze two different native actions on the same Quaternius assets."""

from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .action_films import SOURCES, make_actor
from .rignet_mesh import geometry_hash
from .rignet_topology import digest, journal


def prepare(cache, previous, original, output, workers):
    first = json.loads(SOURCES.read_text())
    other = json.loads(SOURCES.with_name("repeat.json").read_text())
    initial = journal(previous / "freeze.jsonl", "model")
    if len(initial) != 24 or set(initial) != {r["name"] for r in first}:
        raise ValueError("Incomplete earlier rig cohort")
    for a, b in zip(first, other, strict=True):
        if (
            a["name"] != b["name"] or a["sha256"] != b["sha256"]
            or len(set(a["actions"] + b["actions"])) != 4
        ):
            raise ValueError("The two pairs must be distinct on identical source files")
    for sub in ("bare", "reference", "films", "prior"):
        (output / sub).mkdir(parents=True)
    with ProcessPoolExecutor(workers) as pool:
        records = list(pool.map(make_actor, [(row, cache, output) for row in other]))
    lines = []
    for film in records:
        uid = film["name"]
        row = initial[uid]
        predicted = previous / (uid + ".npz")
        path = original / "reference" / predicted.name
        if digest(predicted) != row["frozen"] or digest(path) != row["reference"]:
            raise ValueError("Changed rig or source data")
        with np.load(path) as a, np.load(output / "reference" / predicted.name) as b:
            # Film manifests hash native float32 coordinates. The pose solver
            # converts to float64 before quantizing, including rounding ties.
            if (
                film["geometry"] != geometry_hash(b["vertices"])
                or row["positions"] != geometry_hash(b["vertices"].astype(float))
            ):
                raise ValueError("Geometry hash mismatch")
            if any(not np.array_equal(a[key], b[key]) for key in ("vertices", "faces", "pivots", "parents", "indices", "weights")):
                raise ValueError("Rest surface or artist rig changed")
            for clip in b["surfaces"]:
                if any(np.allclose(ref, clip, rtol=0., atol=1.e-4) for ref in a["surfaces"]):
                    raise ValueError("Repeated trajectory")
        shutil.copyfile(predicted, output / "prior" / predicted.name)
        lines.append(json.dumps({**row, "earlier_reference": row["reference"], "reference": film["reference"]}))
    (output / "prior/freeze.jsonl").write_text("\n".join(lines) + "\n")
    (output / "films/index.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "previous", "original", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    prepare(**vars(parser.parse_args()))
