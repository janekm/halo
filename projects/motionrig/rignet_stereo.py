"""Calibrate a predicted rig on front and side rest-coordinate films.

Fit inputs consist of a rest mesh, its specialist rig and RGB images. Reference
angles, depths, vertices in motion and rig labels stay on the rendering side.
A shared sparse 3D probe isolates the resulting rig. An image-only probe tests
the separate cost of having to estimate even the new poses from pixels.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from .capture_fit import surface_markers
from .eval_video_fit import _surface
from .rignet_capture import evaluation_mass, markers, observe, reference, sample
from .rignet_data import examples
from .rignet_mesh import geometry_hash
from .rignet_topology import deformation, digest, distances, freeze, journal, run, unpack
from .topology_report import read_test, summarize
from .video_fit import Animation
from .view_tracks import decode, render
from .visible_fit import fit_visible, reconstruct_visible

ARMS = ("raw", "front", "coarse", "final")
PAIRS = (("raw", "final"), ("raw", "front"), ("raw", "coarse"), ("front", "final"), ("coarse", "final"))


def probes(x):
    """Up to 512 calibration locations, up to 64 different query locations."""
    _, query = markers(x)
    total = min(len(query) + 512, 2 * len(np.unique(x, axis=0)) // 3)
    return surface_markers(x, total)[len(query):], query


def make_images(args):
    output, item, entry = args
    uid, sha, raw = item
    model = reference(raw)
    x = model["vertices"]
    m, _ = probes(x)
    if entry["asset"] != sha or entry["positions"] != geometry_hash(x):
        raise ValueError("Input geometry differs from the specialist source")
    panels = render(x, model["faces"], sample(uid, model, "calibration"))
    path = output / (uid + ".npz")
    np.savez_compressed(path, x=x, faces=model["faces"], markers=m, panels=panels)
    return {"model": uid, "asset": sha, "glb": entry["glb"], "input": digest(path), "marker_count": len(m)}


def prepare(source, index, group, folder, workers):
    records = journal(index, "model")
    folder.mkdir(parents=True, exist_ok=False)
    jobs = ((folder, item, records[item[0]]) for item in examples(source, group))
    run(workers, jobs, make_images, folder / "input.jsonl")


def conditions(x, m, panels):
    """Blank the side before decoding, including its shared height coordinate."""
    front = panels.copy()
    front[1] = 0
    yield "front", decode(x, m, front)
    coarse = np.minimum(255, np.rint(panels.astype(float) / 8) * 8).astype(np.uint8)
    yield "coarse", decode(x, m, coarse, th=7.)
    yield "final", decode(x, m, panels)


def variants(x, faces, parents, initial, m, panels):
    yield "raw", parents, initial
    for name, (tracks, q) in conditions(x, m, panels):
        yield name, *reconstruct_visible(x, faces, parents, initial, m, tracks, q)


def score_one(args):
    folder, row, uid, sha, raw = args
    if uid != row["model"] or sha != row["asset"]:
        raise ValueError("Frozen identities differ from labeled inputs")
    model = reference(raw)
    x, f = model["vertices"], model["faces"]
    m, q = probes(x)
    mass = evaluation_mass(x, f, m, q)
    target = np.concatenate([sample(uid, model, kind) for kind in ("slow", "fast")])
    observations = observe(target, q)
    # Wider framing for the travelling sweeps, with a constant scale and lens throughout.
    signals, confidence = decode(x, q, render(x, f, target, size=448, zoom=.43), zoom=.43)
    record = {
        "model": uid, "reference_joints": len(model["joints"]), "calibration": len(m), "query": len(q),
        "unseen": int((mass > 0).sum()), "frozen": row.get("frozen"),
        "coverage": (confidence > .2).mean((0, 1)).tolist(),
    }

    def score(tree, skin):
        stats = distances(model, tree, skin, q, observations, target, mass)
        fit = fit_visible(x, tree, skin, q, signals, confidence)
        camera = deformation(_surface(x, tree, fit), target, mass)
        return {**stats, "camera": camera}

    if "failure" in row:
        rigid = Animation(x.mean(0, keepdims=True), np.zeros((len(x), 1), int), np.ones((len(x), 1)), None, None)
        return {**record, "failure": row["failure"], "rigid": score(np.array([-1]), rigid)}
    archive = folder / (uid + ".npz")
    if digest(archive) != row["frozen"]:
        raise ValueError("Fitted rig was modified")
    with np.load(archive) as data:
        record["methods"] = {name: score(*unpack(data, name)) for name in ARMS}
    return record


def report(folder):
    rows = read_test(folder, marker_limit=512)
    result = {"failures": {r["model"]: r["failure"] for r in rows if "failure" in r}}
    for label in ("spatial", "camera"):
        if label == "camera":
            for row in rows:
                group = row["methods"].values() if "methods" in row else [row["rigid"]]
                for scores in group:
                    scores.update(scores["camera"])
        result[label] = {
            "paired": summarize([r for r in rows if "failure" not in r], pairs=PAIRS),
            "including_failures": summarize(rows, pairs=PAIRS),
        }
    (folder / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "freeze", "evaluate", "report"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--rigs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group", choices=("dev", "test"), default="test")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    inputs, frozen, scores = (args.output / key for key in ("inputs", "frozen", "scores"))
    if args.stage == "prepare" and args.source and args.index:
        prepare(args.source, args.index, args.group, inputs, args.workers)
    elif args.stage == "freeze" and args.rigs:
        freeze(inputs, args.rigs, frozen, args.workers, fit=variants, methods=ARMS, signal="panels")
    elif args.stage == "evaluate" and args.source:
        rows = journal(frozen / "freeze.jsonl", "model")
        scores.mkdir(parents=True, exist_ok=False)
        jobs = ((frozen, row, *item) for row, item in zip(rows.values(), examples(args.source, args.group), strict=True))
        run(args.workers, jobs, score_one, scores / "scores.jsonl")
    elif args.stage == "report" and args.group == "test":
        report(args.output)
    else:
        parser.error("Expected source and index for prepare, rigs for freeze, source for evaluate, test for report")


if __name__ == "__main__":
    main()
