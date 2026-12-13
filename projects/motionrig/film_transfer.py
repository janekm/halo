"""Transfer a generated rig across two native actions, with visible colour input only.

The calibration action supplies 16 synchronized pairs of rest-coordinate images.
The second action supplies just six pairs. Hold out 25 intermediate times as
well as all vertices at rest positions not used to address either set of tracks.
The two directions are fit separately. Only the scoring stage reads hidden poses.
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
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline, Slerp

from .action_score import predictions
from .angular_skin import refine
from .animal_transfer import edge_fidelity
from .compare_pis import refine_pis
from .elastic import elastic_surface, fit_offsets
from .eval_video_fit import _surface
from .kinematics import topological_order
from .native_films import CENTER
from .paired_report import paired_effect
from .rig_import import align_rig
from .rignet_capture import evaluation_mass
from .rignet_stereo import probes
from .rignet_topology import digest, journal, run
from .specialist_video import transfer
from .view_tracks import decode, render
from .visible_fit import calibrate_visible, fit_visible, reconstruct_visible

KEYS = np.arange(0, 31, 6)
RIGS = ("raw", "pis_four", "balanced", "calibrated", "pruned")
VARIANTS = (*RIGS, "raw_elastic", "calibrated_elastic", "pruned_elastic", "base", "sft")


def interpolate(parents, pose, offsets, keys=KEYS, *, cubic=False, samples=31):
    """Sample local rotations and parent-space translations on the native playback clock."""
    order, valid = topological_order(parents)
    keys = np.asarray(keys)
    if (
        not valid or keys.ndim != 1 or len(keys) < 2 or keys[0] != 0 or keys[-1] != samples - 1
        or not np.all(np.diff(keys) > 0) or len(pose.roots) != len(keys)
        or offsets.shape != (len(keys), len(parents), 3)
    ):
        raise ValueError("Expected a tree and increasing key times spanning the clip")
    times = np.arange(samples)
    rotations = pose.rotations
    out = np.empty((len(times), len(parents), 3, 3))
    for j in order:
        p = parents[j]
        local = rotations[:, j]
        if p >= 0:
            local = rotations[:, p].swapaxes(-1, -2) @ local
        interp = (RotationSpline if cubic else Slerp)(keys, Rotation.from_matrix(local))(times).as_matrix()
        out[:, j] = out[:, p] @ interp if p >= 0 else interp
    if cubic:
        roots = CubicSpline(keys, pose.roots, bc_type="natural")(times)
        shift = CubicSpline(keys, offsets, bc_type="natural")(times)
        return replace(pose, rotations=out, roots=roots), shift
    i = np.searchsorted(keys[1:-1], times, side="right")
    w = ((times - keys[i]) / np.diff(keys)[i])[:, None]
    roots = (1. - w) * pose.roots[i] + w * pose.roots[i + 1]
    shift = (1. - w[:, :, None]) * offsets[i] + w[:, :, None] * offsets[i + 1]
    return replace(pose, rotations=out, roots=roots), shift


def visible_offsets(x, p, pose, query, observations, confidence):
    """Fit small parent-local translations. Unsupported coordinates retain their prediction."""
    sensor = replace(pose, indices=pose.indices[query], weights=pose.weights[query])
    current = _surface(x[query], p, sensor)
    error = observations - current
    width = .027 * np.ptp(x, axis=0).max()
    target = current + confidence * error / np.sqrt(1 + (error / width) ** 2)
    return fit_offsets(x, p, pose, query, target, axial=.12, slide=.06, penalty=.45, sigma=0.)


def area_skin(x, f, p, skin):
    """Reorder the tree only for the hierarchy solve. Retain original joint IDs in the output."""
    order, valid = topological_order(p)
    if not valid:
        raise ValueError("Invalid hierarchy")
    inv = np.argsort(order)
    tree = np.where(p[order] < 0, -1, inv[p[order]])
    dense = np.zeros((len(x), len(p)))
    np.add.at(dense, (np.arange(len(x))[:, None], skin.indices), skin.weights)
    result = refine(
        torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(f, dtype=torch.long),
        torch.as_tensor(skin.pivots[order], dtype=torch.float32), torch.as_tensor(tree),
        torch.as_tensor(dense[:, order], dtype=torch.float32), balance=True,
    ).numpy()[:, inv]
    ids = np.argsort(-result, axis=1, kind="stable")[:, :4]
    weights = np.take_along_axis(result, ids, axis=1).astype(float)
    return replace(skin, indices=ids, weights=weights / weights.sum(1, keepdims=True))


def prepare(job):
    source, dest, row = job
    uid = row["name"]
    path = source / "reference" / (uid + ".npz")
    bare = source / "bare" / (uid + ".glb")
    if digest(path) != row["reference"]:
        raise ValueError("Changed action source")
    with np.load(path) as data:
        x, f, y = data["vertices"].astype(float), data["faces"], data["surfaces"]
    # One fixed lens, chosen without inspecting motions. Both cameras are orthographic.
    images = np.stack([render(x, f, motion[::2], size=320, zoom=.55) for motion in y])
    file = dest / (uid + ".npz")
    np.savez_compressed(file, x=x, f=f, images=images)
    return {"model": uid, "input": digest(file), "reference": digest(path), "glb": digest(bare), "zoom": row["zoom"]}


def forecast(x, f, p, skin, source, query, texts, zoom, controls):
    """Use an action only for pose recovery after fitting bind data to the other."""
    markers, probes_new = probes(x)
    calibration = decode(x, markers, source, zoom=.55)
    # Query images are sliced before detection. Missing key times are never decoded.
    signal, confidence = decode(x, probes_new, query, zoom=.55)
    rigs = {
        "raw": (p, skin), **controls,
        "calibrated": (p, calibrate_visible(x, f, p, skin, markers, *calibration)),
        "pruned": reconstruct_visible(x, f, p, skin, markers, *calibration),
    }
    curves, valid = {}, {}

    def save(label, parents, pose, shift=None):
        if shift is None:
            shift = np.zeros((len(KEYS), len(parents), 3))
        dense, change = interpolate(parents, pose, shift)
        surface = elastic_surface(x, parents, dense, change)
        if not np.isfinite(surface).all():
            raise ValueError("Nonfinite surface")
        curves[label] = surface.astype("f")

    for name, (tree, bind) in rigs.items():
        pose = fit_visible(x, tree, bind, probes_new, signal, confidence)
        save(name, tree, pose)
        if name in ("raw", "calibrated", "pruned"):
            save(name + "_elastic", tree, *visible_offsets(x, tree, pose, probes_new, signal, confidence))
    # Both language-model arms get the same six unpainted filmstrip frames and
    # the same coordinate detections. The proposal supplies initial angles only.
    for name, text in texts.items():
        initial = replace(skin, pivots=(skin.pivots - CENTER) * zoom + CENTER, roots=(skin.roots - CENTER) * zoom + CENTER)
        prior = transfer((x - CENTER) * zoom + CENTER, initial, p, text)
        valid[name] = prior is not None
        if prior is None:
            curves[name] = curves["raw"]
        else:
            save(name, p, fit_visible(x, p, skin, probes_new, signal, confidence, start=prior[0].rotations))
    if set(curves) != set(VARIANTS):
        raise ValueError("Missing treatment")
    return curves, {"valid": valid, "query_support": float(confidence.mean()), "joints": len(rigs["pruned"][0])}


def load_bind(folder, rigs, entry, raw):
    uid = entry["model"]
    path = folder / (uid + ".npz")
    if (
        digest(path) != entry["input"] or entry["glb"] != raw["sha256"] or raw["seed"] != 42
        or raw["supplied_skeleton"] or not raw["postprocess"]
    ):
        raise ValueError("Frozen images or initial rig settings changed")
    if "output_sha256" not in raw:
        return None, {**entry, "failure": "generation"}
    glb = rigs / "42" / (uid + ".glb")
    if digest(glb) != raw["output_sha256"]:
        raise ValueError("Rig changed")
    with np.load(path) as inputs:
        x, f, images = inputs["x"], inputs["f"], inputs["images"]
    try:
        skin, parents = align_rig(glb, x)
    except ValueError as exc:
        return None, {**entry, "failure": "import", "reason": str(exc)}
    torch.set_num_threads(1)
    seed = int(hashlib.sha256(uid.encode()).hexdigest()[:8], 16)
    torch.manual_seed(seed)
    np.random.seed(seed)
    return (uid, glb, x, f, images, skin, parents), None


def freeze(job):
    dest, folder, rigs, entry, raw, texts = job
    data, failure = load_bind(folder, rigs, entry, raw)
    if failure:
        return failure
    uid, glb, x, f, images, skin, parents = data
    controls = {"balanced": (parents, area_skin(x, f, parents, skin)),
                "pis_four": (parents, refine_pis(x, f, parents, skin, "cpu", weld=True))}
    rows = []
    for i in (0, 1):
        results, meta = forecast(
            x, f, parents, skin, images[1 - i], images[i][:, ::3], texts[i], entry["zoom"], controls,
        )
        output = dest / f"{uid}-{i}.npz"
        np.savez(output, **results)
        rows.append({"action": i, "digest": digest(output), **meta})
    return {**entry, "rig": digest(glb), "joints": len(parents), "predictions": rows}


def evaluate(job):
    folder, source, entry, *sample = job
    count = sample[1] if len(sample) > 1 else 31
    keys = np.arange(0, count, 2) if sample else KEYS
    held = np.setdiff1d(np.arange(count), keys)
    if "failure" in entry:
        return entry
    uid = entry["model"]
    path = source / "reference" / (uid + ".npz")
    if digest(path) != entry["reference"]:
        raise ValueError("Reference changed")
    with np.load(path) as raw:
        x, f, y = raw["vertices"], raw["faces"], raw["surfaces"]
    if y.shape != (2, count, len(x), 3) or len(entry["predictions"]) != 2:
        raise ValueError("Wrong number of actions or sample times")
    mass = evaluation_mass(x, f, *probes(x)) / np.ptp(x, axis=0).max()

    def measure(target, surface):
        if surface.shape != target.shape or not np.isfinite(surface).all():
            raise ValueError("Wrong surface or nonfinite values")
        speed = np.diff(surface, axis=0)
        velocity = np.diff(target, axis=0)
        error = np.linalg.norm(surface - target, axis=-1) @ mass
        return {
            "intermediate": float(error[held].mean()), "key": float(error[keys].mean()),
            "velocity": float((np.linalg.norm(speed - velocity, axis=2) @ mass).mean()),
            "travel": float((np.linalg.norm(speed, axis=2) @ mass).sum()),
            "edge": edge_fidelity(x, f, target[held], surface[held]),
        }
    scores = []
    for i, row in enumerate(entry["predictions"]):
        result = folder / f"{uid}-{i}.npz"
        if i != row["action"] or digest(result) != row["digest"]:
            raise ValueError("Changed action prediction")
        with np.load(result) as data:
            names = sample[0] if sample else VARIANTS
            if set(data.files) != set(names):
                raise ValueError("Wrong set of frozen predictions")
            values = {k: measure(y[i], data[k]) for k in names}
        values["rest"] = measure(y[i], np.broadcast_to(x, y[i].shape))
        values["reference"] = measure(y[i], y[i])
        scores.append(values)
    return {**entry, "scores": scores}


def report(rows):
    if len(rows) != 24:
        raise ValueError("Expected all 24 actor attempts")
    ok = [row for row in rows if "scores" in row]
    best = "calibrated_elastic"
    contrasts = [
        *((name, best) for name in ("rest", "raw", "pis_four", "balanced", "raw_elastic", "calibrated", "pruned_elastic")),
        ("raw", "calibrated"), ("raw", "pruned"), ("raw", "raw_elastic"), ("base", "sft"), ("raw", "sft"),
    ]
    return grouped_report(ok, contrasts, [row for row in rows if "failure" in row])


def grouped_report(ok, pairs, failures, *, cohorts=None):
    output = {}
    if cohorts is None:
        cohorts = {"fish": [], "other": []}
        for row in ok:
            cohorts["fish" if row["model"].startswith("cute_fish_pack__") else "other"].append(row)
    for group, group_rows in {"all": ok, **cohorts}.items():
        contrasts = {}
        if not group_rows:
            raise ValueError(f"No valid actors in {group}")
        for left, right in pairs:
            contrasts[f"{left}_to_{right}"] = {
                metric: paired_effect([
                    (row["model"], value[left][metric], value[right][metric]) for row in group_rows for value in row["scores"]
                ]) for metric in group_rows[0]["scores"][0][left]
            }
        means = {
            name: {metric: float(np.mean([s[name][metric] for r in group_rows for s in r["scores"]])) for metric in values}
            for name, values in group_rows[0]["scores"][0].items()
        }
        output[group] = {"count": len(group_rows), "paired": contrasts, "mean": means}
    return {"groups": output, "failures": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "freeze", "evaluate", "report"])
    for key in ("data", "output", "rigs", "texts"):
        parser.add_argument("--" + key, type=Path, required=key == "output")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    folder = args.output
    if args.stage == "prepare":
        records = json.loads((args.data / "films/index.json").read_text())
        folder.mkdir(parents=True)
        run(args.workers, ((args.data, folder, row) for row in records), prepare, folder / "inputs.jsonl")
    elif args.stage == "freeze":
        items = journal(folder / "inputs.jsonl", "model")
        attempts = journal(args.rigs / "records.jsonl", "file")
        texts = {k: predictions(args.texts / (k + ".jsonl"), [{"name": uid} for uid in items]) for k in ("base", "sft")}

        def jobs():
            for uid, row in items.items():
                text = [{k: records[uid, i, "matched"] for k, records in texts.items()} for i in (0, 1)]
                yield folder, folder, args.rigs, row, attempts[uid + ".glb"], text

        run(args.workers, jobs(), freeze, folder / "frozen.jsonl")
    elif args.stage == "evaluate":
        rows = journal(folder / "frozen.jsonl", "model")
        run(args.workers, ((folder, args.data, row) for row in rows.values()), evaluate, folder / "scores.jsonl")
    else:
        scores = journal(folder / "scores.jsonl", "model")
        (folder / "summary.json").write_text(json.dumps(report(list(scores.values())), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
