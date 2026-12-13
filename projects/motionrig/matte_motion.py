"""Pose frozen rigs from plain two-view film and score unobserved sample times.

A calibration movie supplies the fitted rig. Only the other movie, with odd
frames absent, is used for posing. The pose solver has no 3D query tracks.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from .elastic import elastic_surface
from .film_transfer import evaluate, grouped_report, interpolate, visible_offsets
from .matte_study import fit_film
from .matte_tracks import track
from .matte_transfer import ZOOM, arms
from .rignet_mesh import geometry_hash
from .rignet_stereo import probes
from .rignet_topology import digest, journal, run, unpack


def methods(other):
    return ("raw", "raw_smooth", "raw_paint", "raw_fit", other, other + "_fit")


def names(other):
    return (*methods(other), "raw_elastic", "raw_fit_elastic")


def prediction(images, x, f, binding, other, count):
    """The inference interface has one channel per pixel and a known camera transform."""
    if images.shape != (2, (count + 1) // 2, 320, 320) or images.dtype != np.uint8:
        raise ValueError("Expected even-indexed greyscale frames")
    m, _ = probes(x)
    clips = images[:, :, None]
    tracks, quality = track(x, f, m, clips, zoom=ZOOM)
    keys = np.arange(0, count, 2)
    output = {}
    for label in methods(other):
        tree, skin = unpack(binding, label)
        pose, points, confidence = fit_film(x, f, m, clips, tracks, quality, tree, skin, zoom=ZOOM)
        for elastic in ((False, True) if label in ("raw", "raw_fit") else (False,)):
            if elastic:
                initial, offsets = visible_offsets(x, tree, pose, m, points, confidence)
            else:
                initial, offsets = pose, np.zeros((len(keys), len(tree), 3))
            full, shift = interpolate(tree, initial, offsets, keys, samples=count)
            motion = elastic_surface(x, tree, full, shift)
            if not np.isfinite(motion).all():
                raise ValueError("Invalid inferred movement")
            output[label + ("_elastic" if elastic else "")] = motion.astype("f")
    return output


def freeze(job):
    previous, dest, row = job
    cv2.setNumThreads(1)
    uid = row["model"]
    (_, other), count = arms(row)
    outputs = []
    for i in range(2):
        clip = previous / "images" / f"{uid}-{i}.npz"
        rig = previous / "frozen" / f"{uid}-{1 - i}.npz"
        if digest(clip) != row["clips"][i] or digest(rig) != row["bindings"][1 - i]["digest"]:
            raise ValueError("Wrong film or calibration action")
        with np.load(clip) as data, np.load(rig) as binding:
            if set(data.files) != {"x", "f", "images"} or geometry_hash(data["x"]) != row["positions"]:
                raise ValueError("Unexpected input channel or rest positions")
            result = prediction(data["images"], data["x"], data["f"], binding, other, count)
        path = dest / clip.name
        np.savez_compressed(path, **result)
        outputs.append({"action": i, "digest": digest(path)})
    return {**row, "predictions": outputs}


def report(rows, other):
    pairs = [
        ("rest", "raw"), ("raw", "raw_fit"), ("raw_smooth", "raw_fit"), ("raw_paint", "raw_fit"),
        (other, other + "_fit"), (other, "raw_fit"), ("raw", "raw_elastic"),
        ("raw_fit", "raw_fit_elastic"), ("raw_elastic", "raw_fit_elastic"), ("raw", "raw_fit_elastic"),
    ]
    sets = None
    if other == "pis":
        sets = {key: [r for r in rows if r["pack"] == key] for key in ("animals", "rocket")}
    return grouped_report(rows, pairs, [], cohorts=sets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "evaluate", "report"))
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rows = journal(args.previous / "freeze.jsonl", "model")
    if not rows or len({arms(r) for r in rows.values()}) != 1:
        raise ValueError("Mixed or empty cohort")
    (_, other), count = arms(next(iter(rows.values())))
    if len(rows) != (26 if other == "pis" else 24):
        raise ValueError("Incomplete cohort")
    dest = args.output
    if args.stage == "freeze":
        dest.mkdir(parents=True)
        jobs = ((args.previous, dest, r) for r in rows.values())
        return run(args.workers, jobs, freeze, dest / "freeze.jsonl")
    poses = journal(dest / "freeze.jsonl", "model")
    if poses.keys() != rows.keys() or any(any(poses[k][a] != b for a, b in r.items()) for k, r in rows.items()):
        raise ValueError("Incomplete or changed predictions")
    if args.stage == "evaluate":
        jobs = ((dest, args.source, r, names(other), count) for r in poses.values())
        return run(args.workers, jobs, evaluate, dest / "scores.jsonl")
    results = journal(dest / "scores.jsonl", "model")
    if results.keys() != poses.keys() or any(any(results[k][a] != b for a, b in r.items()) for k, r in poses.items()):
        raise ValueError("Mismatched scores")
    out = report(list(results.values()), other)
    (dest / "summary.json").write_text(json.dumps(out, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
