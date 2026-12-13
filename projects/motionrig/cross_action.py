"""Freeze rigs from one authored clip and evaluate the other in a separate process."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from .action_score import direct
from .kinematics import compute_bone_lengths, topological_order
from .matte_transfer import evaluate, fit_action
from .native_films import CENTER
from .rig_import import align_rig
from .rignet_mesh import geometry_hash
from .rignet_topology import digest, journal, run
from .schema import RigMotionPrediction, parse_prediction
from .video_fit import Animation, initialize_animation

NETWORKS = ("base", "sft")
STARTS = (*NETWORKS, "base_still", "sft_still", "token")
TIMES = (0, 6, 12, 20, 26, 32)
RECIPE = STARTS, 33
MIN_LENGTH = 3.0


def rigid(x):
    center = (x.min(0) + x.max(0)) / 2
    return np.array([-1]), Animation(center[None], np.zeros((len(x), 1), dtype=int), np.ones((len(x), 1)), None, None)


def contract_short_bones(prediction: RigMotionPrediction) -> RigMotionPrediction:
    """Merge short edges upwards, preserving surviving indices in source order.

    A child must still clear the length threshold after its parent is removed.
    Only the rest skeleton determines which joints survive. This operation
    changes neither the decoder output journal nor the competition verifier.
    """
    parents = prediction.parents
    order, valid = topological_order(parents)
    if not valid:
        raise ValueError("Expected one rooted hierarchy")
    rest = prediction.rest_positions
    representative = np.arange(len(parents))
    for i in order[1:]:
        p = representative[parents[i]]
        if np.linalg.norm(rest[i] - rest[p]) < MIN_LENGTH:
            representative[i] = p
    kept = np.flatnonzero(representative == np.arange(len(parents)))
    if len(kept) == len(parents):
        return prediction
    ids = np.searchsorted(kept, representative)
    joints = [
        replace(prediction.joints[i], id=k, parent=int(ids[parents[i]]) if parents[i] >= 0 else -1)
        for k, i in enumerate(kept)
    ]
    motion = prediction.motion
    if motion is not None:
        frames = [
            replace(f, pos=f.pos[kept], contacts=sorted({int(ids[j]) for j in f.contacts})) for f in motion.keyframes
        ]
        motion = replace(motion, keyframes=frames)
    return replace(prediction, joints=joints, motion=motion)


def proposal(x, zoom, text, *, contract=False):
    """Only the predicted binding is passed to calibration. Reset the motion for every arm."""
    prediction = parse_prediction(text)
    if prediction.parse_error:
        return *rigid(x), "parse"
    parents = prediction.parents
    if not topological_order(parents)[1]:
        return *rigid(x), "tree"
    if not prediction.motion or len(prediction.motion.keyframes) != 6:
        return *rigid(x), "frames"
    t = np.array([k.t for k in prediction.motion.keyframes])
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        return *rigid(x), "time"
    if contract:
        prediction = contract_short_bones(prediction)
        parents = prediction.parents
    lengths = compute_bone_lengths(prediction.rest_positions, parents)[parents >= 0]
    if not len(lengths) or not np.isfinite(lengths).all() or lengths.min() < MIN_LENGTH:
        return *rigid(x), "short"
    anim = initialize_animation(CENTER + (x - CENTER) * zoom, prediction)
    return parents, replace(anim, pivots=CENTER + (anim.pivots - CENTER) / zoom, roots=None, rotations=None), None


def specialist(root, row, x, key, record):
    path = root / "voxel" / "42" / (key + ".glb")
    if (
        record["file"] != path.name
        or record["sha256"] != row["bare"]
        or record["seed"] != 42
        or record["supplied_skeleton"]
        or not record["postprocess"]
    ):
        raise ValueError("Mismatched TokenRig conditions")
    if not record.get("output_sha256"):
        return *rigid(x), "generation"
    if digest(path) != record["output_sha256"]:
        raise ValueError("TokenRig prediction changed")
    try:
        anim, parents = align_rig(path, x)
    except ValueError:
        return *rigid(x), "import"
    return parents, anim, None


def calibrate(job):
    source, folder, row, key, texts, attempt, contract = job
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    name = row["model"]
    results = []
    for direction, sha in enumerate(row["clips"]):
        path = source / "media" / "grey" / f"{name}-{direction}.npz"
        if digest(path) != sha:
            raise ValueError("Calibration clip changed")
        with np.load(path) as data:
            x = data["x"].astype(float)
        if geometry_hash(x) != row["positions"]:
            raise ValueError("Wrong rest geometry")
        rigs = {"token": specialist(source, row, x, key, attempt)}
        merged = {}
        for model in NETWORKS:
            for suffix, clip in (("", str(direction)), ("_still", "still")):
                nameplate = model + suffix
                text = texts[model, clip]
                rigs[nameplate] = proposal(x, row["zoom"], text, contract=contract)
                if contract and rigs[nameplate][2] is None:
                    removed = len(parse_prediction(text).joints) - len(rigs[nameplate][0])
                    if removed:
                        merged[nameplate] = removed
        fields = {}
        failures = {}
        for label, (parents, rig, error) in rigs.items():
            if error:
                failures[label] = error
            fields[label + "_parents"] = parents
            for field in ("pivots", "indices", "weights"):
                fields[label + "_" + field] = getattr(rig, field)
        prior = folder / f"{name}-{direction}-initial.npz"
        np.savez_compressed(prior, **fields)
        dest = folder / f"{name}-{direction}.npz"
        metadata = fit_action(path, sha, row["positions"], prior, dest, RECIPE)
        if contract:
            metadata["contracted"] = merged
        results.append({**metadata, "failures": failures, "initial": digest(prior)})
    return {**row, "key": key, "bindings": results}


def score(job):
    source, folder, row, texts = job
    result = evaluate((source, folder, row), recipe=RECIPE)
    # Direct actions use the same six timestamps as the film, with the whole surface included.
    with np.load(source / "reference" / (row["model"] + ".npz")) as data:
        x, f, motion = data["vertices"].astype(float), data["faces"], data["surfaces"]
    a, b, c = x[f].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=-1)
    weights = np.bincount(f.ravel(), weights=area.repeat(3), minlength=len(x))
    weights /= weights.sum() * np.ptp(x, axis=0).max()
    rows = []
    for k in range(2):
        surfaces = {"rest": np.broadcast_to(x, (6, *x.shape))}
        # The supplemental contraction only affects rig fitting. Keep the direct
        # decoder measurement identical, including the original rest fallbacks.
        binding = row["bindings"][k]
        failures = binding["failures"].keys() | binding.get("contracted", {}).keys()
        for net in NETWORKS:
            surface = None if net in failures else direct(x, row["zoom"], texts[net, str(k)])
            if net not in failures and surface is None:
                raise ValueError("Unrecorded decoder failure")
            surfaces[net] = surfaces["rest"] if surface is None else surface
        rows.append(
            {
                label: [float((np.linalg.norm(y - motion[q, TIMES], axis=2) @ weights).mean()) for q in (k, 1 - k)]
                for label, y in surfaces.items()
            }
        )
    return {**result, "direct_own_other": rows}


def inputs(source):
    study = source / "study"
    lock = json.loads((study / "freeze.json").read_text())["manifest"]
    for name, sha in lock.items():
        if digest(source / name) != sha:
            raise ValueError(f"Changed input {name}")
    names = json.loads((study / "lookup.json").read_text())
    rows = json.loads((study / "selection.json").read_text())
    if [r["model"] for r in rows] != list(names.values()) or len(set(names.values())) != len(rows):
        raise ValueError("Subject order or identity changed")
    expected = [{"key": k, "hashes": r["images"]} for k, r in zip(names, rows, strict=True)]
    if json.loads((source / "films/index.json").read_text()) != expected:
        raise ValueError("Wrong inference films")
    texts = {key: {} for key in names}
    for model in NETWORKS:
        records = [json.loads(line) for line in (source / f"{model}.jsonl").read_text().splitlines()]
        slots = {(key, clip) for key in names for clip in ("0", "1", "still")}
        if len(records) != len(slots) or {(r["key"], r["clip"]) for r in records} != slots:
            raise ValueError(f"Missing or duplicated {model} attempt")
        for item in records:
            texts[item["key"]][model, item["clip"]] = item["text"]
    return names, rows, texts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "score"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--contract-short", action="store_true", help="Separate short-bone sensitivity analysis")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    root, folder = args.source, args.output
    names, rows, texts = inputs(root)
    spec = {p: digest(root / p) for p in ("base.jsonl", "sft.jsonl", "voxel/records.jsonl", "study/freeze.json")}
    if args.contract_short:
        spec["contract_short"] = True
    archive = folder / "freeze.jsonl"
    seal = folder / "seal.json"
    if args.stage == "calibrate":
        attempts = journal(root / "voxel/records.jsonl", "file")
        if {k + ".glb" for k in names} != set(attempts):
            raise ValueError("Require every specialist attempt")
        folder.mkdir(parents=True, exist_ok=False)
        jobs = [
            (root, folder, row, k, texts[k], attempts[k + ".glb"], args.contract_short)
            for k, row in zip(names, rows, strict=True)
        ]
        run(args.workers, jobs, calibrate, archive)
        seal.write_text(json.dumps({**spec, "bindings": digest(archive)}, indent=2) + "\n")
    else:
        if {**spec, "bindings": digest(archive)} != json.loads(seal.read_text()):
            raise ValueError("Check the binding or prediction hashes")
        frozen = journal(archive, "key")
        if {k: r["model"] for k, r in frozen.items()} != names:
            raise ValueError("Incomplete freeze")
        jobs = [(root, folder, frozen[key], texts[key]) for key in names]
        run(args.workers, jobs, score, folder / "scores.jsonl")


if __name__ == "__main__":
    main()
