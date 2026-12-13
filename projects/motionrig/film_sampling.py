"""Follow-up on the same actors, with the 15 odd times withheld from every condition."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from .elastic import elastic_surface
from .film_transfer import KEYS, evaluate, grouped_report, interpolate, load_bind, visible_offsets
from .rignet_stereo import probes
from .rignet_topology import digest, journal, run
from .view_tracks import decode
from .visible_fit import calibrate_visible, fit_visible

ARMS = ("raw", "raw_elastic", "calibrated", "calibrated_elastic")
VARIANTS = tuple(
    f"{name}_{count}{smooth}" for count in (6, 16) for name in ARMS for smooth in ("", "_cubic")
)


def sample_curves(x, f, parents, skin, source, query):
    markers, sensors = probes(x)
    calibrated = calibrate_visible(x, f, parents, skin, markers, *decode(x, markers, source, zoom=.55))
    results = {}
    for keys in (KEYS, np.arange(0, 31, 2)):
        signal, q = decode(x, sensors, query[:, keys // 2], zoom=.55)
        for name, bind in (("raw", skin), ("calibrated", calibrated)):
            pose = fit_visible(x, parents, bind, sensors, signal, q)
            for mode, (params, shift) in (
                ("", (pose, np.zeros_like(pose.rotations[..., 0]))),
                ("_elastic", visible_offsets(x, parents, pose, sensors, signal, q)),
            ):
                for smooth in ("", "_cubic"):
                    curve, delta = interpolate(parents, params, shift, keys, cubic=bool(smooth))
                    surface = elastic_surface(x, parents, curve, delta)
                    if not np.isfinite(surface).all():
                        raise ValueError("Nonfinite predicted surface")
                    results[f"{name}{mode}_{len(keys)}{smooth}"] = surface.astype("f")
    return results


def freeze(job):
    folder, previous, rigs, entry, raw = job
    data, failure = load_bind(previous, rigs, entry, raw)
    if failure:
        return failure
    uid, glb, x, f, images, skin, parents = data
    if digest(glb) != entry["rig"]:
        raise ValueError("Changed rig relative to the six-key study")
    rows = []
    for i, row in enumerate(entry["predictions"]):
        results = sample_curves(x, f, parents, skin, images[1 - i], images[i])
        old = previous / f"{uid}-{i}.npz"
        if digest(old) != row["digest"] or row["action"] != i:
            raise ValueError("Changed original prediction")
        with np.load(old) as controls:
            for name in ARMS:
                np.testing.assert_allclose(results[f"{name}_6"], controls[name], atol=.0001, rtol=1.e-6)
        output = folder / old.name
        np.savez(output, **results)
        rows.append({"action": i, "digest": digest(output), "six": row["digest"]})
    return {**entry, "predictions": rows}


def report(rows):
    if len(rows) != 24:
        raise ValueError("Expected all 24 actors")
    ok = [row for row in rows if "scores" in row]
    pairs = [(f"{k}_6", f"{k}_16") for k in ARMS]
    for count in (6, 16):
        for method in ARMS:
            pairs.append((f"{method}_{count}", f"{method}_{count}_cubic"))
        for smooth in ("", "_cubic"):
            for method in ARMS[:-1]:
                pairs.append((f"{method}_{count}{smooth}", f"calibrated_elastic_{count}{smooth}"))
    return grouped_report(ok, pairs, [row for row in rows if "failure" in row])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "evaluate", "report"))
    for folder in ("data", "rigs", "previous", "output"):
        p.add_argument("--" + folder, type=Path, required=folder == "output")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    root = args.output
    if args.stage == "freeze":
        root.mkdir(parents=True)
        src = journal(args.previous / "frozen.jsonl", "model")
        rigs = journal(args.rigs / "records.jsonl", "file")
        jobs = ((root, args.previous, args.rigs, row, rigs[uid + ".glb"]) for uid, row in src.items())
        run(args.workers, jobs, freeze, root / "frozen.jsonl")
    elif args.stage == "evaluate":
        rows = journal(root / "frozen.jsonl", "model")
        run(args.workers, ((root, args.data, row, VARIANTS) for row in rows.values()), evaluate, root / "scores.jsonl")
    else:
        rows = journal(root / "scores.jsonl", "model")
        (root / "summary.json").write_text(json.dumps(report(list(rows.values())), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
