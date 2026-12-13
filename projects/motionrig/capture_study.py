"""Evaluate one generated rig per actor on new motion-capture clips.

Only the input builder and scorer read artist data. The fitter receives the
rest mesh, a TokenRig prediction, and 128 corresponding 3D surface points.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .capture_fit import fit_capture, pivot_step, surface_markers
from .compare_pis import refine_pis
from .eval_video_fit import _measure, _surface
from .paired_report import paired_effect
from .rig_import import align_rig
from .rocketbox import load_surface
from .skin_guard import constrained_skin, repair_influences
from .video_fit import Animation, condition_skin

logger = logging.getLogger(__name__)
METHODS = ("tokenrig", "pis", "pis_shared", "distance", "repair", "pivots", "unguarded", "guarded", "fixed_motion")


def make_input(source: Path, destination: Path):
    with np.load(source / "reference.npz") as reference:
        vertices, faces = reference["vertices"], reference["faces"]
        markers = surface_markers(vertices, 128)

        def extract(prefix):
            clips = []
            for i in range(3):
                with np.load(source / f"{prefix}{i}.npz") as clip:
                    clips.append(load_surface(reference, clip)[:, markers])
            return np.stack(clips)

        destination.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            destination / "calibration.npz", vertices=vertices, faces=faces, markers=markers,
            tracks=extract("probe"),
        )
        np.savez_compressed(destination / "new_tracks.npz", tracks=extract("transfer"))


def held_back(vertices, faces, parents, skin, markers, tracks):
    """Reserve a quarter of the markers while fitting unseen calibration frames."""
    active, hidden = np.split(np.random.default_rng(127).permutation(len(markers)), [3 * len(markers) // 4])
    motion = fit_capture(vertices, parents, skin, markers[active], tracks[:, active], steps=10)
    surface = _surface(vertices, parents, motion)
    predicted = surface[:, markers[hidden]]
    error = np.linalg.norm(predicted - tracks[:, hidden], axis=-1) / np.ptp(vertices[:, 2])
    motion_stats = _measure(vertices, faces, surface, surface)
    return {
        "mean": float(error.mean()),
        "p95": float(np.percentile(error, 95)),
        "strain": motion_stats["strain_p95"],
        "travel": motion_stats["travel"],
        "penetration": float(np.maximum(0, -surface[..., 2].min(1)).mean() / np.ptp(vertices[:, 2])),
    }


def passes(reference, candidate):
    """Check sparse tracking and playback on calibration data only."""
    return (
        candidate["mean"] <= reference["mean"] + 0.001
        and candidate["p95"] <= reference["p95"] + 0.003
        and candidate["strain"] <= reference["strain"] + 0.005
        and candidate["penetration"] <= reference["penetration"] + 0.002
        and abs(candidate["travel"] - reference["travel"]) <= 0.05 * reference["travel"] + 0.0005
    )


def calibrate(vertices, faces, parents, prior, markers, trajectories, device):
    """Estimate shared pivots and one four-weight skin. No transfer action is visible."""
    if trajectories.shape != (3, 33, len(markers), 3):
        raise ValueError("Expected three complete probes")
    probes = np.concatenate(trajectories[:, ::4])
    validation = np.concatenate(trajectories[:, 2::4])
    baseline = fit_capture(vertices, parents, prior, markers, probes)
    repaired = repair_influences(vertices, parents, baseline)
    motion = fit_capture(vertices, parents, repaired, markers, probes)
    for _ in range(5):
        updated = pivot_step(vertices, parents, motion, markers, probes, prior.pivots, stiffness=0.12)
        motion = fit_capture(vertices, parents, updated, markers, probes, steps=6, initial=motion.rotations)
    guarded = constrained_skin(vertices, faces, parents, motion, device=device, steps=45, radius=0.0015)
    before = held_back(vertices, faces, parents, baseline, markers, validation)
    after = held_back(vertices, faces, parents, guarded, markers, validation)
    accepted = passes(before, after)
    return {
        "tokenrig": prior, "distance": repair_influences(vertices, parents, baseline, use_motion=False),
        "repair": repaired, "pivots": motion,
        "unguarded": condition_skin(vertices, faces, parents, motion, device=device, steps=45),
        "guarded": guarded if accepted else prior,
    }, {"accepted": accepted, "before": before, "after": after}


def freeze(inputs, rig_path, output, device):
    with np.load(inputs / "calibration.npz") as data:
        vertices, faces = data["vertices"].astype(float), data["faces"]
        prior, parents = align_rig(rig_path, vertices)
        variants, gate = calibrate(vertices, faces, parents, prior, data["markers"], data["tracks"], device)
        variants["pis"] = refine_pis(vertices, faces, parents, prior, device)
        variants["pis_shared"] = refine_pis(vertices, faces, parents, prior, device, weld=True)

    output.mkdir(parents=True, exist_ok=True)
    arrays = {"parents": parents}
    for name, rig in variants.items():
        for field in ("pivots", "indices", "weights"):
            arrays[f"{name}_{field}"] = getattr(rig, field)
    np.savez_compressed(output / "skins.npz", **arrays)
    gate.update({
        "rig_sha256": hashlib.sha256(rig_path.read_bytes()).hexdigest(),
        "skin_sha256": hashlib.sha256((output / "skins.npz").read_bytes()).hexdigest(),
        "joints": len(parents),
    })
    (output / "gate.json").write_text(json.dumps(gate, indent=2, allow_nan=False) + "\n")


def read_frozen(folder):
    gate = json.loads((folder / "gate.json").read_text())
    file = folder / "skins.npz"
    if hashlib.sha256(file.read_bytes()).hexdigest() != gate["skin_sha256"]:
        raise ValueError("Frozen rig changed")
    with np.load(file) as data:
        parents = data["parents"]
        methods = {
            name: Animation(
                data[f"{name}_pivots"], data[f"{name}_indices"], data[f"{name}_weights"],
                np.empty((0, len(parents), 3, 3)), np.empty((0, 3)),
            ) for name in METHODS if name != "fixed_motion"
        }
    return methods, parents, gate


def score_transfer(vertices, faces, markers, target, surface):
    metrics = _measure(vertices, faces, target, surface)
    # Remove even UV or hard-normal duplicates of observed locations.
    _, ids = np.unique(vertices, axis=0, return_inverse=True)
    ids = ids.reshape(-1)
    unobserved = ~np.isin(ids, ids[markers])
    a, b, c = vertices[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    mass = np.bincount(faces.ravel(), weights=np.repeat(area, 3), minlength=len(vertices)) * unobserved
    if mass.sum() <= 0:
        raise ValueError("Missing untracked surface")
    mass /= mass.sum()
    height = np.ptp(vertices[:, 2])
    error = np.linalg.norm(surface - target, axis=-1) / height
    delta = np.diff(surface, axis=0) - np.diff(target, axis=0)
    low = (target[..., 2] < 0.025 * height) & unobserved[None]
    metrics.update({
        "untracked_error": float((error @ mass).mean()),
        "untracked_velocity": float((np.linalg.norm(delta, axis=-1) @ mass).mean() / height),
        "untracked_p95": float(np.percentile(error[:, unobserved], 95)),
        "worst_error": float(error.max()),
        "contact_error": float(error[low].mean()) if low.any() else None,
        "penetration": float(np.maximum(0, -surface[..., 2].min(1)).mean() / height),
    })
    return metrics


def evaluate(inputs, reference, output):
    skins, parents, gate = read_frozen(output)
    with np.load(inputs / "calibration.npz") as data:
        vertices, faces, markers = data["vertices"].astype(float), data["faces"], data["markers"]
    with np.load(inputs / "new_tracks.npz") as data:
        tracks = data["tracks"]
    records = []
    for i, clip_tracks in enumerate(tracks):
        poses = {k: fit_capture(vertices, parents, skin, markers, clip_tracks) for k, skin in skins.items()}
        # Isolate the guarded weight pass, keeping calibrated pivots and transforms fixed.
        # If the gate declined, compare against the unchanged prior with its own motion.
        fixed = poses["pivots"] if gate["accepted"] else poses["tokenrig"]
        poses["fixed_motion"] = replace(fixed, indices=skins["guarded"].indices, weights=skins["guarded"].weights)
        with np.load(reference / "reference.npz") as geometry, np.load(reference / f"transfer{i}.npz") as clip:
            target = load_surface(geometry, clip)
        np.testing.assert_allclose(target[:, markers], clip_tracks)
        records.append({
            name: score_transfer(vertices, faces, markers, target, _surface(vertices, parents, poses[name]))
            for name in METHODS
        })
    if len(records) != 3:
        raise ValueError("Expected three transfer clips")
    return {"actor": inputs.name, "gate": gate, "clips": records}


def summary(records):
    result = {}
    comparisons = [(k, "guarded") for k in METHODS if k not in {"guarded", "fixed_motion"}]
    comparisons += [("pivots", "fixed_motion"), ("distance", "repair")]
    for control, variant in comparisons:
        result[control + "_to_" + variant] = {
            metric: paired_effect([
                (r["actor"], c[control][metric], c[variant][metric]) for r in records for c in r["clips"]
                if c[control][metric] is not None and c[variant][metric] is not None
            ])
            for metric in records[0]["clips"][0][control]
            if any(c[control][metric] is not None for r in records for c in r["clips"])
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--rigs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group", choices=("dev", "holdout"), required=True)
    parser.add_argument("--stage", choices=("prepare", "freeze", "evaluate"), required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--actor")
    args = parser.parse_args()
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO)
    directories = sorted(p for p in (args.source / args.group).iterdir() if p.is_dir())
    if len(directories) != (4 if args.group == "dev" else 8):
        raise ValueError("Incomplete actor group")
    base = args.output / args.group
    records = []
    for source in directories:
        if args.actor and source.name != args.actor:
            continue
        logger.info("%s %s", args.stage, source.name)
        inputs = base / "inputs" / source.name
        output = base / "frozen" / source.name
        if args.stage == "prepare":
            make_input(source, inputs)
        elif args.stage == "freeze":
            freeze(inputs, args.rigs / source.with_suffix(".glb").name, output, args.device)
        else:
            records.append(evaluate(inputs, source, output))
    if args.actor and args.actor not in {p.name for p in directories}:
        raise ValueError("Unknown actor")
    if records:
        path = base / ((args.actor or "all") + ".json")
        path.write_text(json.dumps({"records": records, "paired": summary(records)}, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
