"""Set mesh-only correction strengths on validation, then freeze rigs before posing them."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .capture_fit import subtree_weights
from .rig_features import extract
from .rig_import import align_rig
from .rig_prior import RigPrior, apply, predict
from .rig_selection import CONFIRMATION, SIZES, geometry
from .rig_targets import checked_prediction
from .rignet_capture import evaluation_mass, markers, observe, reference, sample
from .rignet_data import examples, indexed, load
from .rignet_mesh import geometry_hash
from .rignet_topology import digest, distances, journal, run, unpack
from .topology_report import summarize
from .video_fit import Animation

LABELS = ("static", "motion", "mixed")
STRATEGIES = (*LABELS, "composed")
METHODS = ("raw", "static", "motion", "mixed", "composed", "pivots", "attachment", "fixed", "final")
PAIRS = (
    ("raw", "final"), ("raw", "static"), ("raw", "motion"), ("raw", "mixed"), ("raw", "composed"),
    ("static", "final"), ("raw", "pivots"), ("raw", "attachment"), ("raw", "fixed"), ("fixed", "final"),
)
METRICS = ("hidden_error", "j2j", "b2b", "velocity_error", "travel", "reference_travel")
IMPORTANCE = np.array([.50, .25, .15, .10])


@lru_cache(maxsize=1)
def checkpoints(root):
    torch.set_num_threads(1)
    results = {name: [] for name in LABELS}
    rows = journal(root / "training.jsonl", "file")
    for name, record in rows.items():
        if digest(root / name) != record["checkpoint"]:
            raise ValueError("Checkpoint hash mismatch")
        results[record["name"]].append(RigPrior.read(root / name))
    if not all(results.values()) or len({len(group) for group in results.values()}) != 1:
        raise ValueError("Incomplete paired ensemble")
    return results


def updates(x, faces, parents, initial, models):
    fields = extract(x, faces, parents, initial)
    effects = {k: predict(v, fields) for k, v in models.items()}
    # Static labels supervise branch count directly. Motion contains independent
    # evidence for placement and influence weights, even if the joint names differ.
    effects["composed"] = replace(effects["motion"], keep=effects["static"].keep)
    return fields, effects


def hypotheses(x, faces, parents, initial, models, choices):
    fields, effects = updates(x, faces, parents, initial, models)
    yield "raw", parents, initial

    def adjusted(k, **opts):
        return apply(x, parents, initial, fields, effects[k], **opts)

    for name in STRATEGIES:
        yield name, *adjusted(name, **choices[name])
    selected = choices["selected"]
    settings = choices[selected]
    yield "pivots", *adjusted(selected, threshold=0., paint=0., shift=settings["shift"])
    yield "attachment", *adjusted(selected, threshold=0., paint=settings["paint"], shift=0.)
    yield "fixed", *adjusted(selected, **{**settings, "threshold": 0.})
    yield "final", *adjusted(selected, **settings)


def probe(uid, model):
    x = model["vertices"]
    m, q = markers(x)
    # Use the exact same queries and evaluation area as the sparse capture
    # study. None of these positions has been observed on this actor before.
    mass = evaluation_mass(x, model["faces"], m, q)
    target = np.concatenate([sample(uid, model, kind) for kind in ("slow", "fast")])
    return q, observe(target, q), target, mass


def proposals(row, rigs, attempt, x, *, seed=42):
    path = checked_prediction(rigs, row, attempt, seed=seed)
    if path is None:
        return {"failure": "generation"}
    if geometry_hash(x) != row["positions"]:
        raise ValueError("Input geometry mismatch")
    try:
        return align_rig(path, x)
    except ValueError as error:
        return {"failure": "import", "reason": str(error)}


def grid():
    return [
        (strategy, {"threshold": t, "shift": j, "paint": p}) for strategy in STRATEGIES
        for t, j, p in itertools.product((0., .35, .5, .65, .8), (0., .5, 1.), (0., .5, 1.))
    ]


def validate_one(args):
    uid, data, row, rigs, attempt, models = args
    if row["group"] != "validation" or row["asset"] != hashlib.sha256(data).hexdigest():
        raise ValueError("Only validation labels may be used for selection")
    model = reference(load(data))
    x = model["vertices"]
    raw = proposals(row, rigs, attempt, x)
    if isinstance(raw, dict):
        return {"model": uid, "group": "validation", **raw}
    a, p = raw
    fields, changes = updates(x, model["faces"], p, a, checkpoints(models))
    points = probe(uid, model)

    def measures(tree, skin):
        record = distances(model, tree, skin, *points)
        return [record[k] for k in METRICS]

    baseline = measures(p, a)
    cache = {}
    values = []
    for name, opts in grid():
        upd = changes[name]
        # Several thresholds give exactly the same tree. Fit it only once.
        cache_key = (
            (upd.keep >= opts["threshold"]).tobytes(),
            upd.shifts.tobytes() if opts["shift"] else None, opts["shift"],
            name if opts["paint"] else None, opts["paint"],
        )
        if cache_key not in cache:
            tree, skin = apply(x, p, a, fields, upd, **opts)
            cache[cache_key] = measures(tree, skin)
        values.append(cache[cache_key])
    return {"model": uid, "group": "validation", "raw": baseline, "grid": values}


def choose(validation_rows):
    """Minimize a fixed weighted ratio of aggregate errors with a motion-retention guard."""
    if any(r.get("group") != "validation" for r in validation_rows):
        raise ValueError("Unexpected cohort")
    rows = [r for r in validation_rows if "failure" not in r]
    base = np.array([r["raw"] for r in rows])
    estimates = np.array([r["grid"] for r in rows])
    if (
        not len(rows) or estimates.shape != (len(rows), len(grid()), len(METRICS))
        or not np.isfinite(estimates).all() or not np.isfinite(base).all()
    ):
        raise ValueError("Missing or nonfinite validation results")
    ref = base.mean(0)
    means = estimates.mean(0)
    if (ref[:4] <= 0).any() or ref[-1] <= 0:
        raise ValueError("Degenerate validation set")
    costs = means[:, :4] / ref[:4] @ IMPORTANCE
    ok = np.abs(means[:, 4] / ref[5] - 1) <= .05
    result = {"raw": ref.tolist(), "validation_pairs": len(rows), "means": {}, "costs": {}}
    for label in STRATEGIES:
        candidates = [i for i, (name, _) in enumerate(grid()) if label == name and ok[i]]
        if not candidates:
            raise ValueError("No eligible motion-preserving setting")
        best = min(candidates, key=lambda i: costs[i])
        result[label] = grid()[best][1]
        result["costs"][label] = float(costs[best])
        result["means"][label] = means[best].tolist()
    result["selected"] = min(("motion", "mixed", "composed"), key=result["costs"].get)
    return result


def freeze_one(args):
    uid, x, f, row, rigs, attempt, models, settings, out, seed = args
    result = {"model": uid, "input": row["glb"], "prediction": attempt.get("output_sha256")}
    raw = proposals(row, rigs, attempt, x, seed=seed)
    result["seed"] = seed
    if isinstance(raw, dict):
        return {**result, **raw}
    initial, parents = raw
    arrays = {}
    for name, tree, skin in hypotheses(x, f, parents, initial, checkpoints(models), settings):
        subtree_weights(skin.indices, skin.weights, tree)
        if not np.isfinite(skin.pivots).all():
            raise ValueError("Nonfinite pivots")
        for key, val in (("parents", tree), ("pivots", skin.pivots), ("indices", skin.indices), ("weights", skin.weights)):
            arrays[name + "_" + key] = val
    file = out / (uid + ".npz")
    np.savez_compressed(file, **arrays)
    return {**result, "frozen": digest(file)}


def evaluate_one(args):
    uid, raw, row, folder = args
    model = reference(raw)
    x = model["vertices"]
    inputs = probe(uid, model)
    result = {
        "model": uid, "unseen": int((inputs[-1] > 0).sum()), "reference_joints": len(model["joints"]),
        "frozen": row.get("frozen"),
    }
    if "failure" in row:
        rigid = Animation(x.mean(0, keepdims=True), np.zeros((len(x), 1), int), np.ones((len(x), 1)), None, None)
        return {**result, "failure": row["failure"], "rigid": distances(model, np.array([-1]), rigid, *inputs)}
    archive = folder / (uid + ".npz")
    if digest(archive) != row["frozen"]:
        raise ValueError("Changed rig after freeze")
    with np.load(archive, allow_pickle=False) as fitted:
        result["methods"] = {name: distances(model, *unpack(fitted, name), *inputs) for name in METHODS}
    return result


def read_source(source, rows, group):
    if group == "test":
        for uid, sha, d in examples(source, group):
            if rows[uid]["asset"] != sha:
                raise ValueError("Mismatched test asset")
            yield uid, d
        return
    with indexed(source) as (archive, files, test):
        if set(rows) & set(test):
            raise ValueError("This cohort overlaps the official test")
        for uid, row in rows.items():
            data = archive.read(files[uid])
            if hashlib.sha256(data).hexdigest() != row["asset"]:
                raise ValueError("Changed asset before evaluation")
            yield uid, load(data)


def registered(index, group):
    size = {**SIZES, "confirmation": CONFIRMATION, "test": 270}[group]
    data = {k: v for k, v in journal(index, "model").items() if v["group"] == group}
    if len(data) != size:
        raise ValueError("Unexpected group size")
    return data


def create(args):
    group = args.group
    if group == "validation" and args.seed != 42:
        raise ValueError("Validation was fixed on seed 42")
    if (args.stage == "validate") != (group == "validation"):
        raise ValueError("Choose hyperparameters only on the validation split")
    rows = registered(args.index, group)
    rigs, models, folder = args.rigs, args.models, args.output
    attempts = journal(rigs / "records.jsonl", "file")
    if set(attempts) != {uid + ".glb" for uid in rows}:
        raise ValueError("Specialist records do not match expected cohort")
    folder.mkdir(parents=True, exist_ok=False)
    if group == "validation":
        with indexed(args.source) as (archive, files, test):
            if set(test) & set(rows):
                raise ValueError("Validation overlaps test")
            tasks = (
                (uid, archive.read(files[uid]), r, rigs, attempts[uid + ".glb"], models)
                for uid, r in rows.items()
            )
            run(args.workers, tasks, validate_one, folder / "records.jsonl")
        val = list(journal(folder / "records.jsonl", "model").values())
        result = choose(val)
        result.update({"models": digest(models / "training.jsonl"), "validation": digest(folder / "records.jsonl")})
        (folder / "selection.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    else:
        selected = json.loads(args.selection.read_text())
        if digest(models / "training.jsonl") != selected["models"]:
            raise ValueError("Ensemble changed after validation")
        saved = list(journal(args.selection.parent / "records.jsonl", "model").values())
        if (
            digest(args.selection.parent / "records.jsonl") != selected["validation"]
            or any(selected.get(k) != v for k, v in choose(saved).items())
        ):
            raise ValueError("Validation choice changed")
        with indexed(args.source) as (archive, files, _):
            # geometry() reads only the triangles and xyz, with no pose or rig labels.
            tasks = (
                (uid, *geometry(archive.read(files[uid])), row, rigs, attempts[uid + ".glb"], models, selected, folder, args.seed)
                for uid, row in rows.items()
            )
            run(args.workers, tasks, freeze_one, folder / "freeze.jsonl")
        (folder / "selection.json").write_bytes(args.selection.read_bytes())


def report(index, group, folder):
    rows = registered(index, group)
    frozen = journal(folder / "freeze.jsonl", "model")
    scores = journal(folder / "scores.jsonl", "model")
    if not frozen.keys() == scores.keys() == rows.keys():
        raise ValueError("Incomplete cohort")
    for k, v in scores.items():
        if frozen[k].get("frozen") != v.get("frozen") or frozen[k].get("failure") != v.get("failure"):
            raise ValueError("Score does not match frozen prediction")
    valid = [r for r in scores.values() if "failure" not in r]
    summary = {
        "failures": {k: r["failure"] for k, r in scores.items() if "failure" in r},
        "paired": summarize(valid, pairs=PAIRS), "including_failures": summarize(list(scores.values()), pairs=PAIRS),
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validate", "freeze", "evaluate", "report"))
    parser.add_argument("--group", choices=("validation", "unseen", "test", "confirmation"), required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--rigs", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.stage in ("validate", "freeze"):
        if not args.rigs or not args.models or not args.source or (args.stage == "freeze" and not args.selection):
            parser.error("Expected --source, --rigs, --models and --selection when freezing")
        create(args)
    elif args.group == "validation":
        parser.error("Evaluation requires a held-out group")
    elif args.stage == "evaluate" and args.source:
        frozen = journal(args.output / "freeze.jsonl", "model")
        rows = registered(args.index, args.group)
        jobs = ((uid, raw, frozen[uid], args.output) for uid, raw in read_source(args.source, rows, args.group))
        run(args.workers, jobs, evaluate_one, args.output / "scores.jsonl")
    elif args.stage == "report":
        report(args.index, args.group, args.output)
    else:
        parser.error("Evaluation requires --source")


if __name__ == "__main__":
    main()
