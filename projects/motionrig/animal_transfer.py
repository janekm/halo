"""Evaluate frozen four-weight skins on different actions of nonhuman characters."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import torch

from .animal_study import DEVELOPMENT, PACKS
from .capture_fit import fit_capture, surface_markers
from .capture_graph import adjust_pivots, graph_skin
from .capture_study import score_transfer
from .compare_pis import refine_pis
from .eval_video_fit import _surface
from .paired_report import paired_effect
from .rig_import import align_rig
from .rocketbox import load_surface
from .skin_guard import repair_influences
from .verifier import chamfer_j2j
from .video_fit import Animation

logger = logging.getLogger(__name__)
METHODS = ("tokenrig", "distance", "pis", "pis_shared", "pivots", "graph_only", "calibrated")
SEEDS = (42, 43, 44)


def prepare(source, output):
    with np.load(source / "reference.npz") as geo:
        vertices, faces = geo["vertices"], geo["faces"]
        markers = surface_markers(vertices, 64)

        def sample(prefix):
            clips = []
            for i in range(2):
                with np.load(source / f"{prefix}{i}.npz") as clip:
                    clips.append(load_surface(geo, clip)[:, markers])
            return np.stack(clips)

        np.savez_compressed(output / "probes.npz", vertices=vertices, faces=faces, markers=markers, tracks=sample("probe"))
        np.savez_compressed(output / "observations.npz", tracks=sample("transfer"))


def validation_error(vertices, parents, graph, markers, held):
    """Rank skeleton proposals on interleaved probe frames using withheld markers."""
    errors = []
    folds = np.split(np.random.default_rng(71).permutation(len(markers)), 4)
    for hidden in folds:
        visible = np.setdiff1d(np.arange(len(markers)), hidden)
        motion = fit_capture(vertices, parents, graph, markers[visible], held[:, visible])
        predicted = _surface(vertices, parents, motion)[:, markers[hidden]]
        errors.append(np.linalg.norm(predicted - held[:, hidden], axis=-1).mean())
    return float(np.mean(errors) / np.ptp(vertices[:, 2]))


def freeze(folder, rig, label, device):
    # Only the sample positions on the two calibration actions are available at this point.
    with np.load(folder / "probes.npz") as data:
        v, f = data["vertices"].astype(float), data["faces"]
        markers = data["markers"]
        train = np.concatenate(data["tracks"][:, ::3])
        held = np.concatenate(data["tracks"][:, 1::3])
    a, p = align_rig(rig, v)
    first = adjust_pivots(v, p, a, markers, train)
    skin = graph_skin(v, f, p, first, markers, train)
    updated = adjust_pivots(v, p, skin, markers, train, stiffness=.23, iterations=3)
    second = adjust_pivots(v, p, first, markers, train, stiffness=.23, iterations=3)
    controls = {
        "tokenrig": a, "distance": repair_influences(v, p, a, use_motion=False),
        "pivots": second, "graph_only": skin, "calibrated": updated,
        "pis": refine_pis(v, f, p, a, device), "pis_shared": refine_pis(v, f, p, a, device, weld=True),
    }
    arrays = {"parents": p}
    for method, candidate in controls.items():
        for field in ("pivots", "indices", "weights"):
            arrays[f"{method}_{field}"] = getattr(candidate, field)
    path = folder / f"{label}.npz"
    np.savez_compressed(path, **arrays)
    record = {
        "proposal_hash": hashlib.sha256(rig.read_bytes()).hexdigest(),
        "frozen_hash": hashlib.sha256(path.read_bytes()).hexdigest(),
        "validation": validation_error(v, p, updated, markers, held),
    }
    (folder / f"{label}.json").write_text(json.dumps(record, allow_nan=False) + "\n")


def read_rigs(folder, label):
    info = json.loads((folder / f"{label}.json").read_text())
    path = folder / f"{label}.npz"
    if info["frozen_hash"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("Frozen weights changed")
    with np.load(path) as data:
        p = data["parents"]
        skins = {
            k: Animation(
                data[f"{k}_pivots"], data[f"{k}_indices"], data[f"{k}_weights"],
                np.empty((0, len(p), 3, 3)), np.empty((0, 3)),
            ) for k in METHODS
        }
    return p, skins, info


def select(rigs):
    """Compare a static ensemble medoid with a choice based only on probe motion."""
    score = np.zeros(len(rigs))
    for i, (_, left, _) in enumerate(rigs):
        for j in range(i):
            error = chamfer_j2j(left["tokenrig"].pivots, rigs[j][1]["tokenrig"].pivots)
            score[i] += error
            score[j] += error
    return int(np.argmin(score)), int(np.argmin([item[2]["validation"] for item in rigs]))


def edge_fidelity(vertices, faces, target, surface):
    """Absolute relative edge-length error, avoiding rewards for flattening real deformation."""
    edges = np.unique(np.sort(faces[:, [[0, 1], [0, 2], [1, 2]]].reshape(-1, 2), axis=1), axis=0)
    s, t = edges.T
    length = np.linalg.norm(vertices[s] - vertices[t], axis=-1)
    ref = np.linalg.norm(target[:, s] - target[:, t], axis=-1)
    pred = np.linalg.norm(surface[:, s] - surface[:, t], axis=-1)
    valid = length > 1e-4
    return float(np.percentile(abs(ref[:, valid] - pred[:, valid]) / length[valid], 95))


def evaluate(folder, source, labels):
    # Freeze and select before accessing any new-action samples.
    rigs = [read_rigs(folder, seed) for seed in labels]
    static, dynamic = select(rigs)
    info = {"actor": folder.name, "static": labels[static], "dynamic": labels[dynamic],
            "proposals": [r[2] for r in rigs], "clips": []}
    with np.load(folder / "probes.npz") as data:
        v, f, markers = data["vertices"].astype(float), data["faces"], data["markers"]
    with np.load(folder / "observations.npz") as data:
        tracks = data["tracks"]
    for i, observed in enumerate(tracks):
        solutions = []
        for p, skins, _ in rigs:
            predictions = {}
            for name, skin in skins.items():
                pose = fit_capture(v, p, skin, markers, observed)
                predictions[name] = _surface(v, p, pose)
            solutions.append(predictions)
        with np.load(source / "reference.npz") as geo, np.load(source / f"transfer{i}.npz") as clip:
            target = load_surface(geo, clip)
        np.testing.assert_allclose(target[:, markers], observed)
        results = []
        for seed, predictions in zip(labels, solutions, strict=True):
            metrics = {}
            for name, surface in predictions.items():
                metrics[name] = score_transfer(v, f, markers, target, surface)
                metrics[name]["edge_error_p95"] = edge_fidelity(v, f, target, surface)
            results.append({"seed": seed, "methods": metrics})
        info["clips"].append({
            "reference": score_transfer(v, f, markers, target, target),
            "trials": results,
            "static": results[static]["methods"]["tokenrig"],
            "static_calibrated": results[static]["methods"]["calibrated"],
            "dynamic": results[dynamic]["methods"]["calibrated"],
        })
    return info


def summarize(records, actors, seeds):
    if len(records) != len(actors) or {r["actor"] for r in records} != set(actors):
        raise ValueError("Missing or extra actors")
    for row in records:
        if len(row["clips"]) != 2 or any([t["seed"] for t in c["trials"]] != list(seeds) for c in row["clips"]):
            raise ValueError("Each actor needs both transfer actions and every proposal")
    comparisons = {}
    for key in (*METHODS[:-1], "static", "static_calibrated"):
        entries = []
        for row in records:
            for clip in row["clips"]:
                if key in METHODS:
                    for trial in clip["trials"]:
                        metrics = trial["methods"]
                        entries.append((row["actor"], metrics[key], metrics["calibrated"]))
                else:
                    entries.append((row["actor"], clip[key], clip["dynamic"]))
        comparisons[key] = {
            metric: paired_effect([(uid, a[metric], b[metric]) for uid, a, b in entries if a[metric] is not None])
            for metric in entries[0][1] if any(a[metric] is not None for _, a, _ in entries)
        }
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--rigs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group", choices=("dev", "holdout"), required=True)
    parser.add_argument("--stage", choices=("prepare", "freeze", "evaluate", "report"), required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--actor")
    args = parser.parse_args()
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate seeds")
    actors = sorted(n for names in PACKS.values() for n in names.split() if (n in DEVELOPMENT) == (args.group == "dev"))
    if args.actor and args.actor not in actors:
        raise ValueError("Unknown actor")
    root = args.output / args.group
    for name in actors:
        if args.actor and args.actor != name:
            continue
        folder = root / name
        folder.mkdir(exist_ok=True, parents=True)
        logger.info("%s %s", args.stage, name)
        if args.stage == "prepare":
            prepare(args.source / args.group / name, folder)
        elif args.stage == "freeze":
            for seed in args.seeds:
                freeze(folder, args.rigs / str(seed) / f"{name}.glb", seed, args.device)
        elif args.stage == "evaluate":
            record = evaluate(folder, args.source / args.group / name, args.seeds)
            (folder / "results.json").write_text(json.dumps(record, allow_nan=False) + "\n")
    if args.stage == "report":
        rows = [json.loads((root / a / "results.json").read_text()) for a in actors]
        summary = summarize(rows, actors, args.seeds)
        (root / "all.json").write_text(json.dumps({"paired": summary, "records": rows}, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
