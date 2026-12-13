"""Fit to one native action from unpainted film, pose and score the other.

Each calibration file contains one action only. Its two orthographic views
supply greyscale pixels, including the initial transition out of rest. No
in-between frames synthesized from artist vertex correspondences are used.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from .capture_fit import fit_capture
from .eval_video_fit import _surface
from .film_transfer import grouped_report
from .matte_study import corrections
from .matte_tracks import render, track
from .prior_transfer import deformation
from .rignet_capture import evaluation_mass, geometry
from .rignet_mesh import geometry_hash
from .rignet_stereo import probes
from .rignet_topology import digest, journal, run, unpack
from .schema import REST_HEIGHT

ZOOM = .55
INPUTS = ("raw", "static")
CASES = ("", "_smooth", "_paint", "_fit")
PAIRS = (
    *((name + arm, name + "_fit") for name in INPUTS for arm in CASES[:-1]),
    ("raw", "static"), ("raw", "static_fit"), ("raw_fit", "static_fit"),
)


def render_action(job):
    source, out, row = job
    uid = row["model"]
    path = source / "reference" / (uid + ".npz")
    if digest(path) != row["reference"]:
        raise ValueError("Changed native movement")
    with np.load(path) as data:
        x, f, y = data["vertices"].astype(float), data["faces"], data["surfaces"]
    if y.shape != (2, 31, len(x), 3) or geometry_hash(x) != row["positions"]:
        raise ValueError("Wrong rest mesh or motion pair")
    clips = []
    for k, motion in enumerate(y):
        path = out / f"{uid}-{k}.npz"
        images = render(x, f, motion[::2], size=320, zoom=ZOOM)
        np.savez_compressed(path, x=x, f=f, images=images)
        clips.append(digest(path))
    return {**row, "clips": clips}


def fit_action(path, clip_hash, positions, frozen, dest):
    """The tracker gets the known rest mesh, its prediction and one movie."""
    if digest(path) != clip_hash:
        raise ValueError("Changed calibration input")
    with np.load(path) as data:
        if set(data.files) != {"x", "f", "images"}:
            raise ValueError("Unexpected calibration channel")
        x, f, images = data["x"], data["f"], data["images"]
    if geometry_hash(x) != positions or images.shape != (2, 16, 320, 320):
        raise ValueError("Wrong input mesh or film dimensions")
    m, _ = probes(x)
    # The original tracker uses a 0.68 lens when reprojecting. Keep the
    # physical field of view the same throughout detection and refinement.
    clips = images[:, :, None]
    signal, quality = track(x, f, m, clips, zoom=ZOOM)
    result = {}
    with np.load(frozen) as data:
        for name in INPUTS:
            tree, prior = unpack(data, name)
            variants = corrections(x, f, m, clips, signal, quality, tree, prior, zoom=ZOOM)
            for suffix, rig in zip(CASES, (prior, *variants), strict=True):
                label = name + suffix + "_"
                result[label + "parents"] = tree
                for k in ("pivots", "indices", "weights"):
                    result[label + k] = getattr(rig, k)
    np.savez_compressed(dest, **result)
    return {"digest": digest(dest), "confidence": float(quality.mean())}


def freeze(job):
    previous, out, row = job
    cv2.setNumThreads(1)
    uid = row["model"]
    prior = previous / (uid + ".npz")
    if digest(prior) != row["frozen"] or len(row["clips"]) != 2:
        raise ValueError("Changed proposal or missing action")
    variants = []
    for k, sha in enumerate(row["clips"]):
        filename = f"{uid}-{k}.npz"
        variants.append(fit_action(out / "images" / filename, sha, row["positions"], prior, out / "frozen" / filename))
    return {**row, "bindings": variants}


def evaluate(job):
    source, folder, row = job
    uid = row["model"]
    path = source / "reference" / (uid + ".npz")
    if digest(path) != row["reference"]:
        raise ValueError("Changed scoring input")
    with np.load(path) as data:
        x, f, j, p, target = (data[k] for k in ("vertices", "faces", "pivots", "parents", "surfaces"))
    x = x.astype(float)
    if geometry_hash(x) != row["positions"] or target.shape != (2, 31, len(x), 3):
        raise ValueError("Unexpected target motion or topology")
    m, query = probes(x)
    length = float(np.ptp(x, axis=0).max())
    mass = evaluation_mass(x, f, m, query) / length
    step = length / 1024.
    scale = REST_HEIGHT / length
    scores = [{}, {}]
    for i, truth in enumerate(target):
        # Only the binding learned from the *other* action is opened at scoring.
        frozen = folder / f"{uid}-{1 - i}.npz"
        if digest(frozen) != row["bindings"][1 - i]["digest"]:
            raise ValueError("Changed or mismatched action binding")
        panel = np.rint(truth[:, query].astype(float) / step) * step
        with np.load(frozen) as data:
            for name in INPUTS:
                for suffix in CASES:
                    key = name + suffix
                    tree, bind = unpack(data, key)
                    measures = geometry(bind.pivots * scale, tree, j * scale, p)
                    pose = fit_capture(x, tree, bind, query, panel)
                    result = deformation(_surface(x, tree, pose), truth, mass)
                    scores[i][key] = {**measures, **result}
    return {**row, "query": len(query), "probes": len(m), "unseen": int((mass > 0).sum()), "scores": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("render", "freeze", "evaluate", "report"))
    for key in ("previous", "data", "output"):
        parser.add_argument("--" + key, type=Path, required=key in ("previous", "output"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = args.output
    initial = journal(args.previous / "freeze.jsonl", "model")
    if len(initial) != 24 or not all("frozen" in v for v in initial.values()):
        raise ValueError("Expected all 24 frozen mesh predictions")

    def read(key, parent):
        rows = journal(out / (key + ".jsonl"), "model")
        if rows.keys() != parent.keys() or any(any(rows[k][a] != b for a, b in v.items()) for k, v in parent.items()):
            raise ValueError("Mismatched native action or prediction")
        return rows

    if args.stage == "render":
        (out / "images").mkdir(parents=True)
        jobs = ((args.data, out / "images", r) for r in initial.values())
        return run(args.workers, jobs, render_action, out / "input.jsonl")
    films = read("input", initial)
    if args.stage == "freeze":
        (out / "frozen").mkdir()
        jobs = ((args.previous, out, r) for r in films.values())
        return run(args.workers, jobs, freeze, out / "freeze.jsonl")
    rigs = read("freeze", films)
    if args.stage == "evaluate":
        jobs = ((args.data, out / "frozen", r) for r in rigs.values())
        return run(args.workers, jobs, evaluate, out / "scores.jsonl")
    scores = read("scores", rigs)
    report = grouped_report(list(scores.values()), PAIRS, [])
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
