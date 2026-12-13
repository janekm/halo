"""Stress-test two-view patch registration with missing, swapped and delayed evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .eval_video_fit import _measure, _surface
from .native_films import CENTER, pair
from .paired_report import paired_effect
from .region_video import observations, paint, patch_targets
from .rig_import import align_rig
from .video_fit import refine_animation

logger = logging.getLogger(__name__)


def synchronize(tracks):
    """Select a small clock shift by agreement of vertical patch positions across cameras."""
    _, mean, _, _ = patch_targets(tracks)
    # Recompute visibility before the same-frame consistency penalty. Otherwise
    # the very samples which reveal a time offset would be downweighted first.
    count = np.stack([(tracks.labels == k).sum((-1, -2)) for k in np.unique(tracks.face_parts)], axis=-1)
    weight = np.where(count < 8, 0., count / np.maximum(1, count.max((0, 1))))
    cost = []
    frames = np.arange(len(mean[0]))
    for lag in (0, -1, 1):
        other = frames + lag
        valid = (other >= 0) & (other < len(frames))
        i, j = frames[valid], other[valid]
        confidence = np.minimum(weight[0, i], weight[1, j])
        diff = np.abs(mean[0, i, :, 2] - mean[1, j, :, 2])
        weighted = (confidence * np.minimum(diff, .15)).sum()
        error = weighted / confidence.sum() if confidence.sum() > 0 else np.inf
        cost.append((error + abs(lag) * .004, abs(lag), lag))
    lag = min(cost)[2]
    labels = tracks.labels.copy()
    labels[1] = labels[1, (frames + lag).clip(0, len(frames) - 1)]
    return replace(tracks, labels=labels), lag


def perturb(tracks, shift):
    """Keep silhouettes intact when erasing identifiers or changing identity."""
    labels = tracks.labels
    n = len(np.unique(tracks.face_parts))
    if n != 10 or shift not in (-1, 0, 1) or labels.shape[:2] != (2, 6):
        raise ValueError("Expected two six-frame views and ten patches")
    delayed = labels.copy()
    delayed[1] = labels[1, (np.arange(6) - shift).clip(0, 5)]
    missing = labels.copy()
    camera, time = np.indices(labels.shape[:2])
    erase = (labels + (time + camera)[..., None, None]) % 2 == 0
    missing[(labels >= 0) & erase] = -1
    swapped = labels.copy()
    # On the middle two samples only, swap adjacent hues in the profile view.
    changed = swapped[1, 2:4]
    changed[changed >= 0] ^= 1
    return tuple(replace(tracks, labels=a) for a in (missing, swapped, delayed))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def solve(job):
    images, rigs, output, row = job
    name = row["name"]
    path = images / (name + ".npz")
    if sha(path) != row["sha256"]:
        raise ValueError("Changed visible inputs")
    with np.load(path) as source:
        v, f, zoom, films = (source[k] for k in ("vertices", "faces", "zoom", "rgb"))
    rig = rigs / row["pack"] / "42" / (name + ".glb")
    skin, p = align_rig(rig, v)
    labels = paint(v, f)

    def camera(x):
        return (x - CENTER) * zoom + CENTER

    skin = replace(skin, pivots=camera(skin.pivots), roots=camera(skin.roots))
    records = []
    for a, rgb in enumerate(films):
        marked = observations(rgb, labels, True)
        partial, swapped, lagged = perturb(marked, (-1, 1)[a])
        synced, correction = synchronize(lagged)
        original, clean_offset = synchronize(marked)
        cases = {
            "mono": observations(rgb, labels, False), "marked": marked, "missing": partial,
            "swapped": swapped, "lagged": lagged, "aligned": synced, "clean_aligned": original,
        }
        result = {}
        for k, tracks in cases.items():
            if k == "clean_aligned" and not clean_offset:
                result[k] = result["marked"]
                continue
            if k == "aligned" and not correction:
                result[k] = result["lagged"]
                continue
            motion = refine_animation(
                camera(v), f, p, skin, None, parts=tracks, part_weight=0. if k == "mono" else 4.,
                fit_rig=False, device="cpu",
            )
            result[k] = ((_surface(camera(v), p, motion) - CENTER) / zoom + CENTER).astype("f")
        dst = output / f"{name}-{a}.npz"
        np.savez(dst, **result)
        records.append({
            "actor": name, "action": a, "pack": row["pack"], "rig_sha256": sha(rig), "sha256": sha(dst),
            "correction": correction, "clean_offset": clean_offset, "applied": (-1, 1)[a],
        })
    return records


def freeze(args):
    actors = json.loads((args.images / "index.json").read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = [(args.images, args.rigs, args.output, row) for row in actors]
    torch.set_num_threads(1)
    with ProcessPoolExecutor(args.workers) as pool, (args.output / "freeze.jsonl").open("x") as stream:
        for records in pool.map(solve, jobs):
            for r in records:
                stream.write(json.dumps(r) + "\n")
            stream.flush()
            logger.info("Frozen %s", records[0]["actor"])


def report(records):
    pairs = [("mono", k) for k in ("marked", "missing", "swapped", "lagged", "aligned")]
    pairs.extend([("marked", "clean_aligned"), ("lagged", "aligned")])
    return {
        "corrected": sum(r["applied"] == r["correction"] for r in records),
        "false_shift": sum(r["clean_offset"] != 0 for r in records),
        "effects": {
            first + "_to_" + last: {
                k: paired_effect([(r["actor"], r["methods"][first][k], r["methods"][last][k]) for r in records])
                for k in records[0]["methods"][first]
            } for first, last in pairs
        },
    }


def score(args):
    records = [json.loads(s) for s in (args.frozen / "freeze.jsonl").read_text().splitlines()]
    required = {(a["name"], t) for a in json.loads((args.images / "index.json").read_text()) for t in (0, 1)}
    if len(records) != len(required) or {(r["actor"], r["action"]) for r in records} != required:
        raise ValueError("Missing or duplicate predictions")
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "rows.jsonl").open("x") as stream:
        for row in records:
            name, t = row["actor"], row["action"]
            mesh, target, _ = pair(args.source / row["pack"] / args.group / name, row["pack"])
            file = args.frozen / f"{name}-{t}.npz"
            if sha(file) != row["sha256"]:
                raise ValueError("Modified result")
            with np.load(file) as data:
                row["methods"] = {
                    k: _measure(mesh["vertices"], mesh["faces"], target[t], data[k]) for k in data
                }
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    (args.output / "summary.json").write_text(json.dumps(report(records), indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "score"))
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rigs", type=Path)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--group", choices=("dev", "holdout"), default="holdout")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.stage == "freeze" and args.rigs:
        freeze(args)
    elif args.stage == "score" and args.frozen and args.source:
        score(args)
    else:
        parser.error("Provide --rigs for freeze or --source and --frozen for score")


if __name__ == "__main__":
    main()
