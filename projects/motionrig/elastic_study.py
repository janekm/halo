"""A matched rotation-only versus stretch/slide study on frozen generated skeletons."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from .animal_transfer import edge_fidelity, read_rigs
from .capture_fit import fit_capture
from .capture_study import read_frozen, score_transfer
from .elastic import elastic_surface, fit_elastic
from .paired_report import paired_effect
from .rocketbox import load_surface

logger = logging.getLogger(__name__)
MODES = {
    "rigid": {"axial": 0., "slide": 0.},
    "length": {"axial": .25, "slide": 0.},
    "elastic": {"axial": .25, "slide": .25},
    "wide": {"axial": .40, "slide": .40, "penalty": 1., "sigma": .4},
}
RIGS = ("tokenrig", "pis", "pis_shared", "calibrated")


def fit_trial(vertices, parents, skins, markers, observed):
    for label in RIGS:
        pose = fit_capture(vertices, parents, skins[label], markers, observed)
        for model, params in MODES.items():
            if label in ("pis", "pis_shared") and model not in ("rigid", "elastic"):
                continue
            out, offsets = fit_elastic(vertices, parents, pose, markers, observed, **params)
            surface = elastic_surface(vertices, parents, out, offsets)
            links = out.pivots - out.pivots[parents]
            rest = np.linalg.norm(links, axis=-1)
            keep = (parents >= 0) & (rest > 1e-6)
            length = np.linalg.norm(links + offsets, axis=-1)
            strain = np.abs(length[:, keep] / rest[keep] - 1)
            yield f"{label}_{model}", surface, {
                "length_p95": float(np.percentile(strain, 95)), "length_max": float(strain.max()),
                "offset_p95": float(np.percentile(np.linalg.norm(offsets[:, keep], axis=-1), 95) / np.ptp(vertices[:, 2])),
            }


def evaluate(root, source, actor, seeds, human):
    if human:
        if list(seeds) != [42]:
            raise ValueError("Human controls use only seed 42")
        inputs = root / "inputs" / actor
        skins, parents, meta = read_frozen(root / "frozen" / actor)
        skins["calibrated"] = skins["guarded"]
        rigs = [(parents, skins, meta)]
    else:
        inputs = root / actor
        rigs = [read_rigs(inputs, seed) for seed in seeds]
    with np.load(inputs / ("calibration.npz" if human else "probes.npz")) as data:
        vertices, faces, markers = data["vertices"].astype(float), data["faces"], data["markers"]
    with np.load(inputs / ("new_tracks.npz" if human else "observations.npz")) as data:
        observations = data["tracks"]
    records = []
    for index, observed in enumerate(observations):
        for seed, (parents, candidates, meta) in zip(seeds, rigs, strict=True):
            # The fitter has access only to the predicted rig, mesh and sparse marker trajectories.
            solutions = list(fit_trial(vertices, parents, candidates, markers, observed))
            with np.load(source / actor / "reference.npz") as ref, np.load(source / actor / f"transfer{index}.npz") as clip:
                truth = load_surface(ref, clip)
            np.testing.assert_allclose(truth[:, markers], observed)
            methods = {}
            for name, surface, measures in solutions:
                scores = score_transfer(vertices, faces, markers, truth, surface)
                scores["edge_error_p95"] = edge_fidelity(vertices, faces, truth, surface)
                methods[name] = {**scores, **measures}
            records.append({
                "actor": actor, "seed": seed, "action": index,
                "sha256": meta["skin_sha256" if human else "frozen_hash"], "methods": methods,
            })
    return records


def summarize(records, actors, seeds, human):
    expected = {(a, s, c) for a in actors for s in seeds for c in range(3 if human else 2)}
    if len(records) != len(expected) or {(r["actor"], r["seed"], r["action"]) for r in records} != expected:
        raise ValueError("Expected complete action and seed coverage per actor")
    pairs = [(f"{k}_rigid", f"{k}_elastic") for k in RIGS]
    pairs += [(f"{k}_elastic", "calibrated_elastic") for k in RIGS[:-1]]
    pairs += [
        ("tokenrig_rigid", "calibrated_elastic"), ("tokenrig_rigid", "calibrated_rigid"),
        ("calibrated_rigid", "calibrated_length"), ("calibrated_length", "calibrated_elastic"),
        ("calibrated_elastic", "calibrated_wide"),
    ]
    result = {}
    for a, b in pairs:
        result[f"{a}_to_{b}"] = {
            k: paired_effect([
                (r["actor"], r["methods"][a][k], r["methods"][b][k])
                for r in records if r["methods"][a][k] is not None
            ])
            for k in records[0]["methods"][a] if any(r["methods"][a][k] is not None for r in records)
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--actor")
    parser.add_argument("--human", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO)
    actors = sorted(folder.name for folder in args.source.iterdir() if folder.is_dir())
    if len(set(args.seeds)) != len(args.seeds) or not actors:
        raise ValueError("Expected actors and distinct seeds")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.actor:
        if args.actor not in actors:
            raise ValueError("Unexpected actor")
        records = evaluate(args.frozen, args.source, args.actor, args.seeds, args.human)
        (args.output / f"{args.actor}.json").write_text(json.dumps(records, allow_nan=False) + "\n")
        logger.info("Finished %s", args.actor)
    else:
        rows = [r for a in actors for r in json.loads((args.output / f"{a}.json").read_text())]
        report = summarize(rows, actors, args.seeds, args.human)
        (args.output / "all.json").write_text(json.dumps({"records": rows, "paired": report}, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
