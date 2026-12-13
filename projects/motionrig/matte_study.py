"""Ablate correction from matte films, matching both pose and smoothing controls.

The input filenames address only a mesh-only prediction and twelve greyscale
motion clips. All rig corrections are serialized before new movements are posed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from .capture_graph import graph_skin
from .compare_pis import refine_pis
from .eval_video_fit import _surface
from .matte_tracks import align, render, track
from .pivot_fit import marginal_step
from .prior_study import read_source, registered
from .rignet_capture import evaluation_mass, observe, reference, sample
from .rignet_mesh import geometry_hash
from .rignet_stereo import probes
from .rignet_topology import digest, distances, journal, run, unpack
from .topology_report import summarize
from .video_fit import Animation
from .visible_fit import fit_visible

RAMPS, FRAMES = 12, 6
INPUTS = {"raw": "raw", "static": "static", "combined": "final"}
PAIRS = (
    ("raw", "final"), ("static", "final"), ("combined", "final"), ("combined_smooth", "final"),
    ("combined_paint", "final"), ("raw", "raw_fit"), ("raw_smooth", "raw_fit"), ("raw_paint", "raw_fit"),
    ("static", "static_fit"), ("static_smooth", "static_fit"), ("static_paint", "static_fit"),
    ("static_fit", "final"), ("raw_fit", "final"),
)
CONFIRMATION = (
    ("raw", "static_fit"), ("raw_fit", "static_fit"), ("raw", "static"), ("static", "static_pis"),
    ("static_pis", "static_fit"), ("static", "static_stress"), ("static_fit", "static_stress"),
    ("static_smooth", "static_stress"), ("static_smooth", "static_paint"),
)


def contrasts(group, repeat=False):
    if repeat:
        if group != "confirmation":
            raise ValueError("The seed repeat is defined on the confirmation split")
        return tuple((k, "static_fit") for k in ("raw", "static", "static_smooth", "static_paint"))
    return PAIRS + CONFIRMATION if group == "confirmation" else PAIRS


def jpeg(frames):
    """Encode each greyscale frame independently. A codec failure invalidates the run."""
    output = np.empty_like(frames)
    for index in np.ndindex(frames.shape[:-2]):
        ok, buf = cv2.imencode(".jpg", frames[index], [cv2.IMWRITE_JPEG_QUALITY, 65])
        if not ok:
            raise ValueError("JPEG encoding failed")
        pixels = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        if pixels is None or pixels.shape != frames.shape[-2:]:
            raise ValueError("JPEG decoding failed")
        output[index] = pixels
    return output


def make_input(job):
    uid, data, folder, entry = job
    cv2.setNumThreads(1)
    model = reference(data)
    x, f = model["vertices"], model["faces"]
    if geometry_hash(x) != entry["positions"]:
        raise ValueError("Wrong surface at render time")
    # Each clip begins at the same known rest mesh, with six subsequent frames.
    poses = np.stack([
        sample(uid, model, "calibration", fraction=j / FRAMES)[:RAMPS] for j in range(1, FRAMES + 1)
    ], axis=1)
    frames = poses.reshape(-1, len(x), 3)
    movies = render(x, f, frames).reshape(2, RAMPS, FRAMES, 256, 256)
    extra = {}
    if entry["group"] == "confirmation":
        extra["stress"] = jpeg(render(x, f, frames, key=(.18, .74, .65)).reshape(movies.shape))
    path = folder / (uid + ".npz")
    np.savez_compressed(path, x=x, faces=f, images=movies, **extra)
    return {"model": uid, "input": digest(path), "glb": entry["glb"], "positions": entry["positions"]}


def fit_film(x, f, m, images, tracks, quality, parents, bind, *, zoom=.68):
    """Refine correspondences using only rendered predictions and endpoint pixels."""
    pose = fit_visible(x, parents, bind, m, tracks, quality)
    extent = np.ptp(x, axis=0).max()
    for i, window in enumerate([13, 9, 9]):
        proposal = _surface(x, parents, pose)
        target, q = align(x, f, m, images[:, :, -1], proposal, window=window, zoom=zoom)
        residual = tracks - target
        weight = (.10 + .025 * i) * quality / np.sqrt(1 + (residual / (.015 * extent))**2)
        total = q + weight
        signal = target + residual * weight / np.maximum(1.e-8, total)
        confidence = total.clip(0., 1.)
        pose = fit_visible(x, parents, pose, m, signal, confidence, start=pose.rotations, steps=5)

    return pose, signal, confidence


def corrections(x, f, m, images, tracks, quality, parents, bind, *, zoom=.68):
    """Separate fitted-pose smoothing from weight updates and the coupled pivot solve."""
    pose, signal, confidence = fit_film(x, f, m, images, tracks, quality, parents, bind, zoom=zoom)
    extent = np.ptp(x, axis=0).max()

    def attach(animation, observation):
        points = _surface(x, parents, animation)[:, m]
        delta = signal - points
        if observation:
            points += confidence * delta / np.sqrt(1 + (delta / (.012 * extent))**2)
        return graph_skin(x, f, parents, animation, m, points, ridge=.007, tether=.041, strength=9.)

    smooth = attach(pose, False)
    paint = attach(pose, True)
    shifted = marginal_step(
        x, parents, pose, m, signal, bind.pivots, stiffness=.11, confidence=confidence,
    )
    update = fit_visible(x, parents, shifted, m, signal, confidence, start=pose.rotations, steps=5)
    return smooth, paint, attach(update, True)


def freeze(job):
    previous, out, uid, incoming, start, group, repeat = job
    confirm = group == "confirmation"
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if start["input"] != incoming["glb"] or start["model"] != uid or incoming["model"] != uid:
        raise ValueError("Mismatch between earlier prediction and films")
    if start.get("seed", 42) != (43 if repeat else 42):
        raise ValueError("Generation seed does not match study")
    record = {**incoming, "proposal": start.get("frozen")}
    if "failure" in start:
        return {**record, "failure": start["failure"]}
    path, first = out / "images" / (uid + ".npz"), previous / (uid + ".npz")
    if digest(path) != incoming["input"] or digest(first) != start["frozen"]:
        raise ValueError("Changed image set or predicted rig")
    with np.load(path) as data:
        expected = {"x", "faces", "images"}
        if confirm:
            expected.add("stress")
        if set(data.files) != expected:
            raise ValueError("Unexpected input channel")
        x, f, images = data["x"], data["faces"], data["images"]
        if confirm and not repeat:
            stress = data["stress"]
            if stress.shape != images.shape:
                raise ValueError("Changed sampling in the challenge arm")
    if images.shape != (2, RAMPS, FRAMES, 256, 256) or incoming["positions"] != geometry_hash(x):
        raise ValueError("Unexpected motion input")
    m, _ = probes(x)
    signal, q = track(x, f, m, images)
    arrays = {}
    required = {k for pair in contrasts(group, repeat) for k in pair}
    with np.load(first) as data:
        for key, source in INPUTS.items():
            if key not in required:
                continue
            tree, bind = unpack(data, source)
            settings = {"": bind}
            if key + "_smooth" in required:
                smooth, paint, fitted = corrections(x, f, m, images, signal, q, tree, bind)
                settings.update({"_smooth": smooth, "_paint": paint, "_fit": fitted})
            if "static_stress" in required and key == "static":
                # The stress branch receives neither clean tracks nor the fitted pose.
                settings["_stress"] = corrections(x, f, m, stress, *track(x, f, m, stress), tree, bind)[2]
                seed = int(hashlib.sha256(uid.encode()).hexdigest()[:8], 16)
                torch.manual_seed(seed)
                np.random.seed(seed)
                settings["_pis"] = refine_pis(x, f, tree, bind, "cpu", weld=True)
            for suffix, skin in settings.items():
                name = "final" if key == "combined" and suffix == "_fit" else key + suffix
                arrays[name + "_parents"] = tree
                for k in ("pivots", "indices", "weights"):
                    arrays[name + "_" + k] = getattr(skin, k)
    dest = out / "frozen" / (uid + ".npz")
    np.savez_compressed(dest, **arrays)
    return {**record, "frozen": digest(dest), "confidence": float(q.mean()), "probes": len(m)}


def evaluate(job):
    uid, data, folder, row, group, repeat = job
    model = reference(data)
    x, f = model["vertices"], model["faces"]
    if geometry_hash(x) != row["positions"]:
        raise ValueError("Mismatched identity before scoring")
    m, query = probes(x)
    mass = evaluation_mass(x, f, m, query)
    target = np.concatenate([sample(uid, model, k) for k in ("slow", "fast")])
    points = (query, observe(target, query), target, mass)
    details = {
        "model": uid, "reference_joints": len(model["joints"]), "unseen": int((mass > 0).sum()),
        "frozen": row.get("frozen"),
    }
    if "failure" in row:
        rigid = Animation(x.mean(0, keepdims=True), np.zeros((len(x), 1), int), np.ones((len(x), 1)), None, None)
        return {**details, "failure": row["failure"], "rigid": distances(model, np.array([-1]), rigid, *points)}
    path = folder / (uid + ".npz")
    if digest(path) != row["frozen"]:
        raise ValueError("Changed bind pose")
    with np.load(path) as bindings:
        methods = dict.fromkeys(k for pair in contrasts(group, repeat) for k in pair)
        if set(bindings.files) != {key + "_" + field for key in methods for field in ("parents", "pivots", "indices", "weights")}:
            raise ValueError("Frozen treatment set does not match study")
        results = {name: distances(model, *unpack(bindings, name), *points) for name in methods}
    return {**details, "methods": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("render", "freeze", "evaluate", "report"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--group", choices=("unseen", "test", "confirmation"), required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--repeat", action="store_true", help="Seed 43 on the confirmation cohort")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rows = registered(args.index, args.group)
    pairs = contrasts(args.group, args.repeat)
    out = args.output
    if args.stage == "render":
        out.mkdir(parents=True)
        (out / "images").mkdir()
        jobs = ((uid, data, out / "images", rows[uid]) for uid, data in read_source(args.source, rows, args.group))
        run(args.workers, jobs, make_input, out / "input.jsonl")
    elif args.stage == "freeze":
        incoming = journal(out / "input.jsonl", "model")
        start = journal(args.predictions / "freeze.jsonl", "model")
        if rows.keys() != incoming.keys() or rows.keys() != start.keys():
            raise ValueError("Incomplete initial cohort")
        (out / "frozen").mkdir()
        jobs = ((args.predictions, out, uid, incoming[uid], start[uid], args.group, args.repeat) for uid in rows)
        run(args.workers, jobs, freeze, out / "freeze.jsonl")
    elif args.stage == "evaluate":
        records = journal(out / "freeze.jsonl", "model")
        if rows.keys() != records.keys():
            raise ValueError("Missing predictions")
        jobs = (
            (uid, data, out / "frozen", records[uid], args.group, args.repeat)
            for uid, data in read_source(args.source, rows, args.group)
        )
        run(args.workers, jobs, evaluate, out / "scores.jsonl")
    else:
        scores = journal(out / "scores.jsonl", "model")
        frozen = journal(out / "freeze.jsonl", "model")
        if scores.keys() != rows.keys() or frozen.keys() != rows.keys() or any(
            row.get("frozen") != frozen[k].get("frozen") or row.get("failure") != frozen[k].get("failure")
            for k, row in scores.items()
        ):
            raise ValueError("Invalid score cohort")
        good = [r for r in scores.values() if "failure" not in r]
        expected = {k for pair in pairs for k in pair}
        if any(set(r["methods"]) != expected for r in good):
            raise ValueError("Wrong scoring treatment set")
        settings = {"pairs": pairs, "candidate": "static_fit" if args.group == "confirmation" else "final"}
        results = {
            "failures": {k: r["failure"] for k, r in scores.items() if "failure" in r},
            "paired": summarize(good, **settings),
            "including_failures": summarize(list(scores.values()), **settings),
        }
        (out / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
