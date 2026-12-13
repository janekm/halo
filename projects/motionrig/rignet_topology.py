"""Freeze generated rigs before querying them on unseen deformations.

The prepare stage writes only rest triangles and quantized calibration tracks.
The fit stage takes those files and the specialist predictions. Only the last
stage generates the two test motions and reads artist joint labels for scoring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .capture_fit import fit_capture, subtree_weights
from .capture_graph import calibrate_graph
from .eval_video_fit import _surface
from .kinematics import topological_order
from .motion_branches import reconstruct
from .pivot_fit import calibrate_motion
from .rig_import import align_rig
from .rignet_capture import evaluation_mass, geometry, markers, observe, reference, sample
from .rignet_data import examples
from .rignet_mesh import geometry_hash
from .schema import REST_HEIGHT
from .video_fit import Animation

logger = logging.getLogger(__name__)
METHODS = ("raw", "graph", "fixed", "pruned", "matched", "discovered", "final")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def journal(path, key):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    result = {row[key]: row for row in rows}
    if len(rows) != len(result):
        raise ValueError("Duplicate identity in journal")
    return result


def prepare(source, group, index, output):
    meshes = journal(index, "model")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "input.jsonl").open("x") as file:
        for uid, sha, raw in examples(source, group):
            model = reference(raw)
            x = model["vertices"]
            m, _ = markers(x)
            entry = meshes[uid]
            if entry["asset"] != sha or entry["group"] != group or entry["positions"] != geometry_hash(x):
                raise ValueError("Geometry must match the specialist input")
            data = output / (uid + ".npz")
            np.savez_compressed(data, x=x, faces=model["faces"], markers=m, tracks=observe(sample(
                uid, model, "calibration",
            ), m))
            record = {
                "model": uid, "asset": sha, "glb": entry["glb"], "input": digest(data), "marker_count": len(m),
            }
            print(json.dumps(record), file=file, flush=True)


def variations(x, faces, parents, initial, m, tracks):
    yield "raw", parents, initial
    yield "graph", parents, calibrate_graph(x, faces, parents, initial, m, tracks)
    for name, tree, skin in reconstruct(x, faces, parents, initial, m, tracks):
        yield name, tree, skin
        if name == "pruned":
            # Same last fit budget as final, without the new pivots or links.
            yield "matched", tree, calibrate_motion(x, faces, tree, skin, m, tracks, final=True)


def freeze_one(args):
    inputs, rigs, output, entry, attempt, fit, methods, signal = args
    uid = entry["model"]
    source = inputs / (uid + ".npz")
    if (
        attempt["file"] != uid + ".glb" or attempt["sha256"] != entry["glb"] or attempt["seed"] != 42
        or attempt["supplied_skeleton"] or not attempt["postprocess"] or digest(source) != entry["input"]
    ):
        raise ValueError("Wrong input or generation settings")
    record = {**entry, "rig": attempt.get("output_sha256")}
    if record["rig"] is None:
        return {**record, "failure": "generation"}
    path = rigs / "42" / attempt["file"]
    if digest(path) != record["rig"]:
        raise ValueError("Specialist output was modified")
    with np.load(source) as data:
        x, f, m, signal_data = (data[k] for k in ("x", "faces", "markers", signal))
    try:
        initial, parents = align_rig(path, x)
    except ValueError as error:
        return {**record, "failure": "import", "reason": str(error)}
    arrays, durations = {}, {}
    start = time.monotonic()
    for name, tree, skin in fit(x, f, parents, initial, m, signal_data):
        durations[name] = time.monotonic() - start
        subtree_weights(skin.indices, skin.weights, tree)
        if skin.pivots.shape != (len(tree), 3) or not np.isfinite(skin.pivots).all() or len(skin.indices) != len(x):
            raise ValueError("Invalid fitted rig")
        for key, value in zip(("parents", "pivots", "indices", "weights"), (
            tree, skin.pivots, skin.indices, skin.weights,
        ), strict=True):
            arrays[name + "_" + key] = value
        start = time.monotonic()
    if tuple(durations) != methods:
        raise ValueError("Expected all comparison methods")
    archive = output / (uid + ".npz")
    np.savez_compressed(archive, **arrays)
    return {**record, "seconds": durations, "frozen": digest(archive)}


def run(workers, jobs, fn, path):
    if workers < 1:
        raise ValueError("Expected at least one worker")
    with path.open("x") as out, ProcessPoolExecutor(workers) as pool:
        for i, row in enumerate(pool.map(fn, jobs), 1):
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            logger.info("%s %d / %s", fn.__name__, i, row["model"])


def freeze(inputs, rigs, output, workers, *, fit=variations, methods=METHODS, signal="tracks"):
    rows = journal(inputs / "input.jsonl", "model")
    attempts = journal(rigs / "records.jsonl", "file")
    if {k + ".glb" for k in rows} != set(attempts):
        raise ValueError("Expected one specialist record per model")
    output.mkdir(parents=True, exist_ok=False)
    jobs = (
        (inputs, rigs, output, r, attempts[k + ".glb"], fit, methods, signal) for k, r in rows.items()
    )
    run(workers, jobs, freeze_one, output / "freeze.jsonl")


def unpack(data, name):
    parents, pivots, indices, weights = (data[name + "_" + k] for k in ("parents", "pivots", "indices", "weights"))
    if not topological_order(parents)[1]:
        raise ValueError("Invalid tree")
    # No pose state is carried over from the calibration sequence.
    return parents, Animation(pivots, indices, weights, None, None)


def distances(model, tree, skin, query, observations, target, mass):
    vertices = model["vertices"]
    stats = geometry(skin.pivots, tree, model["joints"], model["parents"])
    fitted = fit_capture(vertices, tree, skin, query, observations)
    return {**stats, **deformation(_surface(vertices, tree, fitted), target, mass)}


def deformation(y, target, mass):
    hidden = np.linalg.norm(y - target, axis=2) @ mass / REST_HEIGHT
    # Avoid counting a discontinuity from the last slow pose to the first fast one.
    def changes(points):
        return np.diff(points.reshape(2, 12, len(mass), 3), axis=1).reshape(-1, len(mass), 3)

    delta, truth = changes(y), changes(target)
    return {
        "hidden_error": float(hidden.mean()), "slow_error": float(hidden[:12].mean()),
        "fast_error": float(hidden[12:].mean()),
        "velocity_error": float((np.linalg.norm(delta - truth, axis=2) @ mass).mean() / REST_HEIGHT),
        "travel": float((np.linalg.norm(delta, axis=2) @ mass).mean() / REST_HEIGHT),
        "reference_travel": float((np.linalg.norm(truth, axis=2) @ mass).mean() / REST_HEIGHT),
    }


def score_one(args):
    folder, row, uid, sha, raw = args
    if uid != row["model"] or sha != row["asset"]:
        raise ValueError("Frozen identities differ from labeled inputs")
    model = reference(raw)
    x = model["vertices"]
    m, q = markers(x)
    mass = evaluation_mass(x, model["faces"], m, q)
    target = np.concatenate([sample(uid, model, kind) for kind in ("slow", "fast")])
    observations = observe(target, q)
    record = {
        "model": uid, "reference_joints": len(model["joints"]), "calibration": len(m), "query": len(q),
        "unseen": int((mass > 0).sum()), "frozen": row.get("frozen"),
    }
    if "failure" in row:
        # Report an explicit common rigid fallback, separately from valid pairs.
        rigid = Animation(x.mean(0, keepdims=True), np.zeros((len(x), 1), int), np.ones((len(x), 1)), None, None)
        score = distances(model, np.array([-1]), rigid, q, observations, target, mass)
        return {**record, "failure": row["failure"], "rigid": score}
    archive = folder / (uid + ".npz")
    if digest(archive) != row["frozen"]:
        raise ValueError("Fitted rig was modified")
    with np.load(archive) as data:
        record["methods"] = {
            name: distances(model, *unpack(data, name), q, observations, target, mass) for name in METHODS
        }
    return record


def evaluate(source, group, folder, output, workers):
    rows = journal(folder / "freeze.jsonl", "model")
    output.mkdir(parents=True, exist_ok=False)
    jobs = ((folder, row, *item) for row, item in zip(rows.values(), examples(source, group), strict=True))
    run(workers, jobs, score_one, output / "scores.jsonl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "freeze", "evaluate"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--rigs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group", choices=("dev", "test"), default="test")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    inputs, frozen = args.output / "inputs", args.output / "frozen"
    if args.stage == "prepare" and args.source and args.index:
        prepare(args.source, args.group, args.index, inputs)
    elif args.stage == "freeze" and args.rigs:
        freeze(inputs, args.rigs, frozen, args.workers)
    elif args.stage == "evaluate" and args.source:
        evaluate(args.source, args.group, frozen, args.output / "scores", args.workers)
    else:
        parser.error("prepare requires --source and --index, freeze requires --rigs, evaluate requires --source")


if __name__ == "__main__":
    main()
