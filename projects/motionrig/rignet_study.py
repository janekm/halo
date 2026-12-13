"""Evaluate four-weight refinement on the artist-initialized RigNet motion test.

The PIS checkout fcbc7e8eaafba5f041ab379f7f8eccdcd25851f5 and its scripts directory go on PYTHONPATH.
The PIS arm runs its unmodified evaluate_model, including dense outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from rebuttal_2026 import run_motion_experiment as upstream

from .angular_skin import refine
from .rignet_data import examples

logger = logging.getLogger(__name__)
CONFIG = argparse.Namespace(
    n_iters=500, n_pairs=16, max_angle=.5, warmup=50, smooth=2., attach=0., lr=.05, seed=20260725,
    eval_seed=20260801, n_eval_poses=64,
)
METHODS = ("constant", "angular")


def tensors(source):
    data = {k: torch.from_numpy(v) for k, v in source.items()}
    return {
        "verts": data["vertices"], "faces": data["faces"], "joints": data["joints"],
        "parents": data["parents"], "weights": upstream.normalize_weights(data["skin"]),
        "category": "unlabeled", "initializer": "artist",
    }


def freeze_one(data):
    v, f, j, p, w = (data[k] for k in ("verts", "faces", "joints", "parents", "weights"))
    results = {}
    for label in METHODS:
        result = refine(v, f, j, p, w, geometry=(label == "angular"))
        if not (result >= 0).all() or not torch.allclose(result.sum(1), torch.ones(len(v)), atol=1e-5):
            raise ValueError("Invalid weight simplex")
        if ((result > 0).sum(1) > 4).any():
            raise ValueError("More than four influences")
        results[label] = result.numpy()
    return results


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(source, group, folder):
    """Do the two deterministic CPU fits before evaluating a single pose."""
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "index.jsonl").open("x") as stream:
        for i, (uid, digest, raw) in enumerate(examples(source, group), 1):
            start = time.monotonic()
            file = folder / (uid + ".npz")
            data = tensors(raw)
            fits = freeze_one(data)
            np.savez_compressed(file, **fits)
            record = {
                "model": uid, "asset": digest, "fitted": sha(file), "both_cpu_s": time.monotonic() - start,
                "input_max_influences": int((data["weights"] > 0).sum(1).max()),
            }
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            logger.info("Frozen %s / %s", i, uid)


@torch.no_grad()
def measure(uid, data, fits, device):
    """Use upstream held-out rotations and metrics on the two frozen alternatives."""
    v, f, j, p, initial = (data[k].to(device) for k in ("verts", "faces", "joints", "parents", "weights"))
    seed = upstream.stable_seed(uid, CONFIG.eval_seed)

    def sample(n, k):
        return upstream.sample_local_rotations(n, len(j), CONFIG.max_angle, seed + k, device)

    poses = sample(CONFIG.n_eval_poses, 0)
    r1, r2 = sample(CONFIG.n_pairs, 1), sample(CONFIG.n_pairs, 2)
    inverse = upstream.build_rest_transforms(j, p)

    def lbs(weights):
        return upstream.lbs_forward(v, weights, j, p, poses, A0_inv=inverse)

    def surface(points):
        return upstream.scalar_surface_summary(upstream.rotation_invariant_surface_metrics(v, points, f))

    original = lbs(initial)
    results = {}
    for name, weights in fits.items():
        weights = torch.as_tensor(weights, device=device)
        fitted = lbs(weights)
        results[name] = {
            "surface_final": surface(fitted),
            "motion": upstream.motion_preservation_metrics(v, original, fitted, initial, weights),
            "bone_activity": upstream.bone_activity_attachment_metrics(v, initial, weights, j, p, poses),
            "heldout_pis_final": float(upstream.pis_residual_loss(v, weights, j, p, r1, r2, a0_inv=inverse)),
        }
    return surface(original), results


def assess(uid, data, fits, device, *, compact=None):
    """Replay every PIS score on the returned baseline before accepting a comparison."""
    control, baseline = upstream.evaluate_model(uid, data, device, CONFIG)
    if compact is not None:
        fits = {**fits, "pis_four": compact(baseline)}
    initial, other = measure(uid, data, {**fits, "replay": baseline}, device)
    for k, value in initial.items():
        np.testing.assert_allclose(value, control["surface_initial"][k], rtol=1e-5, atol=1e-7)
    replay = other.pop("replay")
    for name, values in replay.items():
        if isinstance(values, dict):
            for key, value in values.items():
                np.testing.assert_allclose(value, control[name][key], rtol=1e-5, atol=1e-7)
        else:
            np.testing.assert_allclose(values, control[name], rtol=1e-5, atol=1e-7)
    return control, baseline, other


def evaluate(source, group, folder, output, device, resume):
    entries = [json.loads(line) for line in (folder / "index.jsonl").read_text().splitlines()]
    expected = 270 if group == "test" else 8
    if len(entries) != expected or len({r["model"] for r in entries}) != expected:
        raise ValueError("Missing or duplicate RigNet predictions")
    output.mkdir(exist_ok=True, parents=True)
    journal = output / "rows.jsonl"
    done = [json.loads(line) for line in journal.read_text().splitlines()] if resume else []
    if [r["model"] for r in done] != [r["model"] for r in entries[:len(done)]]:
        raise ValueError("Inconsistent RigNet checkpoint")
    with journal.open("a" if resume else "x") as stream:
        for i, ((uid, digest, raw), row) in enumerate(zip(examples(source, group), entries, strict=True)):
            path = folder / (uid + ".npz")
            if row["model"] != uid or row["asset"] != digest or row["fitted"] != sha(path):
                raise ValueError("Changed RigNet inputs")
            if i < len(done):
                if done[i]["source"] != row or done[i]["pis"]["optimization"]["iterations"] != CONFIG.n_iters:
                    raise ValueError("Changed RigNet experiment")
                continue
            data = tensors(raw)
            with np.load(path) as file:
                fits = {k: file[k] for k in METHODS}
            control, _, other = assess(uid, data, fits, device)
            result = {"model": uid, "source": row, "pis": control, **other}
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            stream.flush()
            logger.info("Scored %d / %s", i + 1, uid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "evaluate"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--group", choices=("dev", "test"), default="test")
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.stage == "freeze":
        freeze(args.source, args.group, args.folder)
    elif args.output:
        evaluate(args.source, args.group, args.folder, args.output, torch.device(args.device), args.resume)
    else:
        parser.error("--output required for evaluation")


if __name__ == "__main__":
    main()
