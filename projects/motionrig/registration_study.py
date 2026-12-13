"""Test whole-body registration and temporal smoothing on the same unseen frames."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from .eval_video_fit import _surface
from .film_transfer import evaluate, grouped_report, interpolate
from .matte_study import fit_film
from .matte_tracks import track
from .matte_transfer import ZOOM, arms
from .rignet_mesh import geometry_hash
from .rignet_stereo import probes
from .rignet_topology import digest, journal, run, unpack
from .root_registration import filter_pose, local_motion, rigid, templates
from .temporal_registration import choose_pose, image_guided_pose, temporal_refit

LABELS = ("raw", "raw_fit", "rigid", "turn", "turn_fit", "smooth", "smooth_fit")
PAIRS = (
    ("rest", "smooth_fit"), ("raw", "turn"), ("raw_fit", "turn_fit"), ("rigid", "turn"),
    ("turn", "smooth"), ("turn_fit", "smooth_fit"), ("raw_fit", "smooth_fit"),
    ("turn", "turn_fit"), ("smooth", "smooth_fit"), ("raw", "smooth_fit"),
)


TRAJECTORIES = ("chosen", "chosen_fit", "temporal", "temporal_fit", "cubic", "cubic_fit")
CONTRASTS = (
    ("raw_fit", "temporal_fit"), ("turn_fit", "temporal_fit"), ("smooth_fit", "temporal_fit"),
    ("raw", "temporal"), ("raw", "temporal_fit"), ("raw_fit", "chosen_fit"),
    ("chosen_fit", "temporal_fit"), ("chosen", "chosen_fit"), ("temporal", "temporal_fit"),
    ("temporal_fit", "cubic_fit"), ("cubic", "cubic_fit"),
)


GUIDED = ("guided", "guided_fit")
GUIDED_PAIRS = (
    ("raw_fit", "guided_fit"), ("chosen_fit", "guided_fit"), ("temporal_fit", "guided_fit"),
    ("guided", "guided_fit"), ("raw", "guided"), ("raw", "guided_fit"),
)


def predict(x, f, images, binding, bank, count, *, temporal=False, guided=False):
    """Register a global rotation separately in each clip. No extra marker input."""
    m, _ = probes(x)
    keys = np.arange(0, count, 2)
    if images.shape != (2, len(keys), 320, 320) or images.dtype != np.uint8:
        raise ValueError("Expected two even-time grayscale filmstrips")
    initial = rigid(x, f, m, images, bank, zoom=ZOOM)

    if temporal:
        tracks, quality = track(x, f, m, images[:, :, None], zoom=ZOOM)

    def sample(pose, tree, *, cubic=False):
        offsets = np.zeros((len(keys), len(tree), 3))
        dense, _ = interpolate(tree, pose, offsets, keys, samples=count, cubic=cubic)
        return _surface(x, tree, dense).astype("f")

    result = {"rigid": sample(initial, np.array([-1]))}
    for name, suffix in (("raw", ""), ("raw_fit", "_fit")):
        tree, skin = unpack(binding, name)
        pose = local_motion(x, f, m, images, initial, tree, skin, zoom=ZOOM)
        result["turn" + suffix] = sample(pose, tree)
        result["smooth" + suffix] = sample(filter_pose(pose), tree)
        if temporal:
            direct = fit_film(x, f, m, images[:, :, None], tracks, quality, tree, skin, zoom=ZOOM)[0]
            chosen = choose_pose(x, f, m, images, tree, [direct, pose], zoom=ZOOM)
            result["chosen" + suffix] = sample(chosen, tree)
            refined = temporal_refit(x, f, m, images, tree, chosen, zoom=ZOOM)
            result["temporal" + suffix] = sample(refined, tree)
            result["cubic" + suffix] = sample(refined, tree, cubic=True)
            if guided:
                final = image_guided_pose(x, f, m, images, tree, chosen, refined, zoom=ZOOM)
                result["guided" + suffix] = sample(final, tree, cubic=True)
    return result


def freeze(job):
    previous, control, out, row, temporal, guided = job
    cv2.setNumThreads(1)
    uid = row["model"]
    count = arms(row)[1]
    outputs = []
    for i, saved in enumerate(row["predictions"]):
        filename = f"{uid}-{i}.npz"
        clip = previous / "images" / filename
        rig = previous / "frozen" / f"{uid}-{1 - i}.npz"
        control_file = control / filename
        if (
            i != saved["action"] or digest(control_file) != saved["digest"]
            or digest(clip) != row["clips"][i] or digest(rig) != row["bindings"][1 - i]["digest"]
        ):
            raise ValueError("Mismatched binding, clip, or frozen reference arm")
        with np.load(clip) as data, np.load(rig) as binding:
            if set(data.files) != {"x", "f", "images"} or geometry_hash(data["x"]) != row["positions"]:
                raise ValueError("Unexpected channels or geometry")
            if i == 0:
                bank = templates(data["x"], data["f"], zoom=ZOOM)
            result = predict(data["x"], data["f"], data["images"], binding, bank, count, temporal=temporal, guided=guided)
        with np.load(control_file) as old:
            for key in ("raw", "raw_fit"):
                result[key] = old[key]
        dest = out / filename
        np.savez_compressed(dest, **result)
        outputs.append({"action": i, "digest": digest(dest)})
    return {**row, "predictions": outputs, "control": row["predictions"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "evaluate", "report"))
    for key in ("previous", "control", "output", "source"):
        parser.add_argument("--" + key, type=Path, required=key in ("output", "control"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--temporal", action="store_true")
    parser.add_argument("--guided", action="store_true")
    args = parser.parse_args()
    if args.guided:
        args.temporal = True
    labels = LABELS + TRAJECTORIES if args.temporal else LABELS
    pairs = PAIRS + CONTRASTS if args.temporal else PAIRS
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.guided:
        labels += GUIDED
        pairs += GUIDED_PAIRS
    controls = journal(args.control / "freeze.jsonl", "model")
    if len({arms(v) for v in controls.values()}) != 1:
        raise ValueError("Expected a single comparison cohort")
    count = arms(next(iter(controls.values())))[1]
    if len(controls) != (26 if count == 33 else 24) or any(len(r["predictions"]) != 2 for r in controls.values()):
        raise ValueError("Incomplete control set")
    out = args.output
    if args.stage == "freeze":
        out.mkdir(parents=True)
        jobs = ((args.previous, args.control, out, r, args.temporal, args.guided) for r in controls.values())
        return run(args.workers, jobs, freeze, out / "freeze.jsonl")
    poses = journal(out / "freeze.jsonl", "model")
    if poses.keys() != controls.keys() or any(
        poses[k]["control"] != r["predictions"] or any(
            poses[k][a] != v for a, v in r.items() if a != "predictions"
        ) for k, r in controls.items()
    ):
        raise ValueError("Incomplete prediction set")
    if args.stage == "evaluate":
        jobs = ((out, args.source, r, labels, count) for r in poses.values())
        return run(args.workers, jobs, evaluate, out / "scores.jsonl")
    rows = journal(out / "scores.jsonl", "model")
    baseline = journal(args.control / "scores.jsonl", "model")
    if rows.keys() != poses.keys() or rows.keys() != baseline.keys():
        raise ValueError("Incomplete study")
    for k, row in rows.items():
        if any(row[n] != value for n, value in poses[k].items()):
            raise ValueError("Changed movement predictions")
        for result, control in zip(row["scores"], baseline[k]["scores"], strict=True):
            if any(result[n] != control[n] for n in ("raw", "raw_fit", "reference", "rest")):
                raise ValueError("Baseline does not reproduce")
    sets = None
    if count == 33:
        sets = {key: [r for r in rows.values() if r["pack"] == key] for key in ("animals", "rocket")}
    report = grouped_report(list(rows.values()), pairs, [], cohorts=sets)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
