"""Separate the film-conditioned model, automatic rig and video solver on two actions per actor."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .eval_video_fit import _measure, _surface
from .film_transport import transport_pose
from .native_films import CENTER, check, pair, read_images
from .paired_report import paired_effect
from .rig_import import align_rig
from .specialist_video import transfer
from .video_fit import condition_skin, initialize_animation, refine_animation

logger = logging.getLogger(__name__)
MODELS = ("base", "sft")
STARTS = ("neutral", *MODELS)


def prepare(index, source, output, group):
    """Stage rest geometry and camera calibration separately from the native clips."""
    output.mkdir(parents=True, exist_ok=True)
    for row in index:
        name = row["name"]
        mesh, _, zoom = pair(source / row["pack"] / group / name, row["pack"])
        np.savez_compressed(
            output / f"{name}.npz", vertices=mesh["vertices"], faces=mesh["faces"], zoom=zoom,
        )


def completions(path, actors):
    entries = [json.loads(line) for line in path.read_text().splitlines()]
    table = {(e["name"], e["action"]): e["text"] for e in entries}
    expected = {(uid, i) for uid in actors for i in range(2)}
    if len(entries) != len(table) or set(table) != expected:
        raise ValueError("Missing or duplicate action predictions")
    return table


def solve(v, f, zoom, film, path, prompts, device):
    skin, parents = align_rig(path, v)

    def camera(x):
        return (x - CENTER) * zoom + CENTER

    vertices = camera(v)
    skin = replace(skin, roots=camera(skin.roots), pivots=camera(skin.pivots))
    initial = {"neutral": skin}
    surfaces = {"static": np.broadcast_to(vertices, (6, len(v), 3))}
    valid = {}
    for label in MODELS:
        proposed = transfer(vertices, skin, parents, prompts[label])
        valid[label] = proposed is not None
        if proposed is not None:
            initial[label], pred = proposed
            direct = initialize_animation(vertices, pred)
            surfaces[label] = _surface(vertices, pred.parents, direct)
        else:
            surfaces[label] = surfaces["static"]
    for label in STARTS:
        if label not in initial:
            # Invalid completions retain the neutral fit of the same film.
            for k in list(surfaces):
                if k.startswith("neutral_"):
                    surfaces[label + k[7:]] = surfaces[k]
            continue
        proposal = initial[label]
        wide = transport_pose(vertices, f, parents, proposal, film, device=device)
        for suffix, begin in (("_local", proposal), ("_transport", wide)):
            mode = label + suffix
            rigid = refine_animation(vertices, f, parents, begin, film, device=device, fit_rig=False)
            fixed = condition_skin(vertices, f, parents, rigid, device=device)
            joint = refine_animation(vertices, f, parents, begin, film, device=device, fit_rig=True)
            calibrated = condition_skin(vertices, f, parents, joint, device=device)
            for key, result in (("_pose", rigid), ("_skin", fixed), ("_joint", calibrated)):
                surfaces[mode + key] = _surface(vertices, parents, result)
    if len(surfaces) != 21 or not all(np.isfinite(x).all() for x in surfaces.values()):
        raise ValueError("Missing or nonfinite action solutions")
    return valid, {k: ((y - CENTER) / zoom + CENTER).astype("f") for k, y in surfaces.items()}


def freeze(index, args):
    texts = {k: completions(args.predictions / f"{k}.jsonl", [s["name"] for s in index]) for k in MODELS}
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / "freeze.jsonl").open("x") as stream:
        for row in index:
            name = row["name"]
            glb = args.rigs / row["pack"] / "42" / f"{name}.glb"
            _, *clips = read_images(args.images, row)
            with np.load(args.source / f"{name}.npz") as mesh:
                for action, film in enumerate(clips):
                    prompts = {k: texts[k][name, action] for k in MODELS}
                    valid, solutions = solve(
                        mesh["vertices"], mesh["faces"], mesh["zoom"].item(), film, glb, prompts, args.device,
                    )
                    dest = args.output / f"{name}-{action}.npz"
                    np.savez(dest, **solutions)
                    header = {
                        "actor": name, "pack": row["pack"], "action": action, "valid": valid,
                        "rig": hashlib.sha256(glb.read_bytes()).hexdigest(),
                        "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                    }
                    stream.write(json.dumps(header) + "\n")
                    stream.flush()
                    logger.info("Frozen %s action %d", name, action)


def score_actor(row, actions, source, frozen):
    name = row["name"]
    mesh, target, _ = pair(source / name, row["pack"])
    v, f = mesh["vertices"], mesh["faces"]
    a, b, c = v[f].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=-1)
    mass = np.bincount(f.ravel(), weights=np.repeat(area, 3), minlength=len(v))
    mass /= mass.sum() * np.ptp(v[:, 2])
    for action in range(2):
        entry = actions[name, action]
        path = frozen / f"{name}-{action}.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("Solution changed between generation and scoring")
        scores = {}
        with np.load(path) as motions:
            for method, points in motions.items():
                measures = _measure(v, f, target[action], points)
                swapped = np.mean(np.linalg.norm(target[1 - action] - points, axis=-1) @ mass)
                measures["other_minus_own"] = float(swapped - measures["surface_error"])
                scores[method] = measures
        yield {**entry, "methods": scores}


def summarize(records, index):
    expected = {(r["name"], a) for r in index for a in (0, 1)}
    if len(records) != len(expected) or {(r["actor"], r["action"]) for r in records} != expected:
        raise ValueError("Expected two films for every actor")
    comparisons = [("static", "base"), ("static", "sft"), ("base", "sft")]
    for init in STARTS:
        for target in ("pose", "joint"):
            comparisons.append((f"{init}_local_{target}", f"{init}_transport_{target}"))
        for stage in ("local", "transport"):
            for target in ("skin", "joint"):
                comparisons.append((f"{init}_{stage}_pose", f"{init}_{stage}_{target}"))
    for stage in ("local", "transport"):
        for target in ("pose", "joint"):
            for init in ("neutral", "base"):
                comparisons.append((f"{init}_{stage}_{target}", f"sft_{stage}_{target}"))

    def paired(first, second):
        return {
            k: paired_effect([(r["actor"], r["methods"][first][k], r["methods"][second][k]) for r in records])
            for k in records[0]["methods"][first]
        }

    absolute = {}
    for key in records[0]["methods"]:
        margins = [
            np.mean([r["methods"][key]["other_minus_own"] for r in records if r["actor"] == entry["name"]])
            for entry in index
        ]
        absolute[key] = {
            "correct_pairs": int(np.sum(np.array(margins) > 1e-8)),
            "wrong_pairs": int(np.sum(np.array(margins) < -1e-8)),
            "ties": int(np.sum(np.abs(margins) <= 1e-8)),
        }
    return {
        "usable": {model: sum(r["valid"][model] for r in records) for model in MODELS},
        "assignment": absolute, "paired": {a + "_to_" + b: paired(a, b) for a, b in comparisons},
    }


def score(index, args):
    lines = (args.frozen / "freeze.jsonl").read_text().splitlines()
    actions = {(a["actor"], a["action"]): a for a in map(json.loads, lines)}
    if len(lines) != len(actions) or len(lines) != 2 * len(index):
        raise ValueError("Missing or duplicate film solutions")
    args.output.mkdir(exist_ok=True, parents=True)
    results = []
    with (args.output / "rows.jsonl").open("x") as stream:
        for row in index:
            source = args.source / row["pack"] / args.group
            for record in score_actor(row, actions, source, args.frozen):
                results.append(record)
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            logger.info("Scored %s", row["name"])
    report = summarize(results, index)
    (args.output / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "freeze", "score"))
    for option in ("images", "source", "output", "predictions", "frozen", "rigs"):
        parser.add_argument("--" + option, type=Path, required=option in ("images", "source", "output"))
    parser.add_argument("--group", default="holdout", choices=("dev", "holdout"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    index = json.loads((args.images / "index.json").read_text())
    check(index, args.group)
    if args.stage == "prepare":
        prepare(index, args.source, args.output, args.group)
    elif args.stage == "freeze":
        if not args.rigs or not args.predictions:
            parser.error("Freeze needs --rigs and --predictions")
        freeze(index, args)
    else:
        if not args.frozen:
            parser.error("Score needs --frozen")
        score(index, args)


if __name__ == "__main__":
    main()
