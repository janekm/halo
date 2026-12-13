"""Produce supervision for a small mesh-only corrector, on training meshes only.

The static arm receives one-to-one matches to the artist skeleton and transferred
artist skin. The motion arm receives targets recovered by fitting 3D samples,
without a match between its joints and those of the artist.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .capture_fit import subtree_weights
from .motion_branches import active_links
from .pivot_fit import calibrate_motion
from .rig_features import extract
from .rig_import import align_rig
from .rig_selection import SIZES, key
from .rignet_capture import markers, observe, reference, sample
from .rignet_data import indexed, load
from .rignet_mesh import geometry_hash
from .rignet_topology import digest, journal, run

SAMPLES = 384


def label_skin(features, dense):
    """Map a vertex distribution to the available four influences, respecting welded positions."""
    first = np.unique(features.remap, return_index=True)[1]
    projected = np.take_along_axis(dense[first], features.influences, axis=1) * features.allowed
    support = projected.sum(1, keepdims=True)
    return np.where(support > .1, projected / np.maximum(1.e-9, support), features.base)


def static_labels(model, initial, features):
    """One-to-one joint matching, and the nearest available proxy for unmatched artist bones."""
    distance = cdist(initial.pivots, model["joints"])
    rows, cols = linear_sum_assignment(distance)
    keep = np.zeros(len(initial.pivots), bool)
    keep[rows] = True
    joints = initial.pivots.copy()
    joints[rows] = model["joints"][cols]
    proxy = distance.argmin(0)
    proxy[cols] = rows
    mapped = model["weights"] @ np.eye(len(keep))[proxy]
    return joints, keep, label_skin(features, mapped)


def motion_labels(x, f, parents, initial, features, m, tracks):
    fitted = calibrate_motion(x, f, parents, initial, m, tracks)
    keep = active_links(x, parents, fitted, m, tracks)
    dense, _ = subtree_weights(fitted.indices, fitted.weights, parents)
    return fitted.pivots, keep, label_skin(features, dense)


def training_arrays(uid, model, initial, parents):
    x, f = model["vertices"], model["faces"]
    fields = extract(x, f, parents, initial)
    m, _ = markers(x)
    tracks = observe(sample(uid, model, "calibration"), m)
    # Sample the union of nontrivial old and neighboring distributions.
    eligible = np.flatnonzero(fields.allowed.sum(1) >= 2)
    rng = np.random.default_rng(int(key(uid)[:16], 16))
    take = rng.choice(eligible if len(eligible) else len(fields.vertex), SAMPLES, replace=len(eligible) < SAMPLES)
    output = {k: getattr(fields, k) for k in ("node", "polar", "relation")}
    for name in ("vertex", "influences", "base", "allowed"):
        output[name] = getattr(fields, name)[take]
    output["root"] = parents < 0
    for source, (joints, keep, weights) in (
        ("static", static_labels(model, initial, fields)),
        ("motion", motion_labels(x, f, parents, initial, fields, m, tracks)),
    ):
        delta = fields.direction * (joints - initial.pivots) / np.ptp(x, axis=0).max()
        delta /= np.maximum(1., np.linalg.norm(delta, axis=1, keepdims=True) / .06)
        output[source + "_delta"] = delta.astype("f")
        output[source + "_keep"] = keep | (parents < 0)
        output[source + "_weight"] = weights[take].astype("f")
    return output


def checked_prediction(directory, entry, record, *, seed=42):
    if (
        record["file"] != entry["model"] + ".glb" or entry["glb"] != record["sha256"]
        or record["seed"] != seed or record["supplied_skeleton"] or not record["postprocess"]
    ):
        raise ValueError("Specialist prediction is not from the declared inputs")
    if "output_sha256" not in record:
        return None
    path = directory / str(seed) / record["file"]
    if digest(path) != record["output_sha256"]:
        raise ValueError("Specialist output was modified")
    return path


def process_one(args):
    folder, out, row, attempt, data = args
    uid = row["model"]
    if row["group"] != "train" or hashlib.sha256(data).hexdigest() != row["asset"]:
        raise ValueError("Only registered training data is eligible")
    ref = reference(load(data))
    x = ref["vertices"]
    if geometry_hash(x) != row["positions"]:
        raise ValueError("Wrong mesh")
    path = checked_prediction(folder, row, attempt)
    result = {"model": uid, "asset": row["asset"], "prediction": attempt.get("output_sha256")}
    if path is None:
        return {**result, "failure": "generation"}
    try:
        initial, parents = align_rig(path, x)
    except ValueError as error:
        return {**result, "failure": "import", "reason": str(error)}
    arrays = training_arrays(uid, ref, initial, parents)
    file = out / (uid + ".npz")
    np.savez_compressed(file, **arrays)
    return {
        **result, "target": digest(file), "joints": len(parents),
        "static": int(arrays["static_keep"].sum()), "motion": int(arrays["motion_keep"].sum()),
    }


def training_split(index):
    rows = journal(index, "model")
    train = {uid: r for uid, r in rows.items() if r["group"] == "train"}
    if len(train) != SIZES["train"] or len(rows) != sum(SIZES.values()):
        raise ValueError("Incomplete screening index")
    return train


def prepare(source, index, rigs, output, workers, start, stop):
    """A range of the lexicographically ordered training names can run as the generator advances."""
    train = training_split(index)
    names = sorted(train, key=lambda s: s + ".glb")
    if not 0 <= start < stop <= len(names):
        raise ValueError("Invalid training range")
    # A later line can be in flight. The requested prefix must be complete and unique.
    lines = (rigs / "records.jsonl").read_text().splitlines(keepends=True)[:stop]
    if len(lines) != stop or not lines[-1].endswith("\n"):
        raise ValueError("Required specialist batch has not finished")
    attempts = [json.loads(line) for line in lines]
    if [r["file"] for r in attempts] != [uid + ".glb" for uid in names[:stop]]:
        raise ValueError("Unexpected specialist order")
    output.mkdir(parents=True, exist_ok=False)
    with indexed(source) as (archive, files, test):
        if set(test) & train.keys():
            raise ValueError("A test identity entered the training set")
        jobs = (
            (rigs, output, train[uid], attempt, archive.read(files[uid]))
            for uid, attempt in zip(names[start:stop], attempts[start:stop], strict=True)
        )
        run(workers, jobs, process_one, output / "records.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--rigs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=SIZES["train"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    prepare(args.source, args.index, args.rigs, args.output, args.workers, args.start, args.stop)
