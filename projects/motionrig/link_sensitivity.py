"""Isolate the translation cap while keeping damping and filtering fixed.

This is a sensitivity analysis of an existing result. It does not select a
different solver or tune the reported estimate.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from .animal_transfer import read_rigs
from .capture_fit import fit_capture
from .capture_study import score_transfer
from .elastic import elastic_surface, fit_elastic
from .paired_report import paired_effect
from .rocketbox import load_surface

logger = logging.getLogger(__name__)

CAPS = (5, 25, 40)


def measure(inputs, source, record):
    actor, seed, action = record["actor"], record["seed"], record["action"]
    folder = inputs / actor
    parents, skins, meta = read_rigs(folder, seed)
    if meta["frozen_hash"] != record["sha256"]:
        raise ValueError("Input rig changed since the matched study")
    with np.load(folder / "probes.npz") as data:
        v, f, ids = data["vertices"].astype(float), data["faces"], data["markers"]
    with np.load(folder / "observations.npz") as data:
        y = data["tracks"][action]
    initial = fit_capture(v, parents, skins["calibrated"], ids, y)
    surfaces = {}
    for cap in CAPS:
        pose, offsets = fit_elastic(v, parents, initial, ids, y, axial=cap / 100, slide=cap / 100)
        surfaces[str(cap)] = elastic_surface(v, parents, pose, offsets)
    with np.load(source / actor / "reference.npz") as ref, np.load(source / actor / f"transfer{action}.npz") as clip:
        target = load_surface(ref, clip)
    scores = {k: score_transfer(v, f, ids, target, pred) for k, pred in surfaces.items()}
    for key, value in scores["25"].items():
        np.testing.assert_allclose(value, record["methods"]["calibrated_elastic"][key], atol=1e-8, rtol=1e-7)
    return {"actor": actor, "seed": seed, "action": action, "scores": scores}


def report(rows):
    items = {(r["actor"], r["seed"], r["action"]) for r in rows}
    actors = {r["actor"] for r in rows}
    if (
        len(actors) != 18 or len(rows) != len(items)
        or items != {(a, s, c) for a in actors for s in (42, 43, 44) for c in (0, 1)}
    ):
        raise ValueError("Expected 18 animals with two actions and three seeds each")
    return {
        str(cap): {
            k: paired_effect([(r["actor"], r["scores"]["25"][k], r["scores"][str(cap)][k]) for r in rows])
            for k in rows[0]["scores"]["25"]
        }
        for cap in CAPS if cap != 25
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("frozen", "source", "study", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--actor")
    args = parser.parse_args()
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO)
    records = json.loads(args.study.read_text())["records"]
    actors = sorted({r["actor"] for r in records})
    args.output.mkdir(parents=True, exist_ok=True)
    if args.actor:
        if args.actor not in actors:
            raise ValueError("Unexpected actor")
        result = [measure(args.frozen, args.source, r) for r in records if r["actor"] == args.actor]
        (args.output / f"{args.actor}.json").write_text(json.dumps(result, allow_nan=False) + "\n")
        logger.info("Finished %s", args.actor)
    else:
        rows = [r for name in actors for r in json.loads((args.output / f"{name}.json").read_text())]
        out = {"records": rows, "paired": report(rows)}
        (args.output / "all.json").write_text(json.dumps(out, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
