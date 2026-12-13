"""Direct, unoptimized motion accuracy for held-out native action pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .action_films import SOURCES, digest
from .action_prompts import CONDITIONS
from .eval_video_fit import _measure, _surface
from .kinematics import topological_order
from .native_films import CENTER
from .paired_report import paired_effect
from .schema import parse_prediction
from .video_fit import initialize_animation

MODELS = ("base", "sft")


def direct(vertices, zoom, text):
    prediction = parse_prediction(text)
    if (
        prediction.parse_error or not prediction.motion or len(prediction.motion.keyframes) != 6
        or not topological_order(prediction.parents)[1]
        or np.any(np.diff([k.t for k in prediction.motion.keyframes]) <= 0)
    ):
        return None
    v = (vertices - CENTER) * zoom + CENTER
    y = _surface(v, prediction.parents, initialize_animation(v, prediction))
    if not np.isfinite(y).all():
        return None
    return (y - CENTER) / zoom + CENTER


def predictions(path, sources):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    result = {(r["name"], r["action"], r["condition"]): r["text"] for r in rows}
    expected = {(s["name"], a, k) for s in sources for a in range(2) for k in CONDITIONS}
    if len(result) != len(rows) or set(result) != expected:
        raise ValueError("Require one prediction per model, actor, action and condition")
    return result


def score_one(mesh, decoded, uid, action):
    v, f = mesh["vertices"], mesh["faces"]
    target = mesh["surfaces"][:, ::6]
    a, b, c = v[f].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=-1)
    mass = np.bincount(f.ravel(), weights=np.repeat(area, 3), minlength=len(v))
    mass /= mass.sum() * np.ptp(v[:, 2])
    ratio = np.ptp(v[:, 2]) / np.ptp(v, axis=0).max()
    static = np.broadcast_to(v, target[action].shape)

    def compare(points):
        stats = _measure(v, f, target[action], points)
        other = np.mean(np.linalg.norm(target[1 - action] - points, axis=-1) @ mass)
        stats["other_minus_own"] = float(other - stats["surface_error"])
        stats["extent_error"] = float(stats["surface_error"] * ratio)
        stats["frame_error"] = (np.linalg.norm(target[action] - points, axis=-1) @ mass).tolist()
        return stats

    result = {"static": compare(static), "reference": compare(target[action])}
    valid = {}
    for net in MODELS:
        for kind in CONDITIONS:
            label = net + "_" + kind
            y = direct(v, mesh["zoom"].item(), decoded[net][uid, action, kind])
            valid[label] = y is not None
            result[label] = compare(static if y is None else y)
    return {"actor": uid, "fish": uid.startswith("cute_fish_pack__"), "action": action, "valid": valid, "scores": result}


def summarize(rows):
    actors = sorted({r["actor"] for r in rows})
    if len(rows) != 2 * len(actors) or {(r["actor"], r["action"]) for r in rows} != {
        (uid, i) for uid in actors for i in (0, 1)
    }:
        raise ValueError("Expected exactly two actions per actor")
    result = {"actors": len(actors), "methods": {}, "paired": {}}
    for k in rows[0]["scores"]:
        margins = [np.mean([r["scores"][k]["other_minus_own"] for r in rows if r["actor"] == uid]) for uid in actors]
        result["methods"][k] = {
            "usable": sum(r["valid"].get(k, True) for r in rows),
            "correct": int((np.array(margins) > 1.e-8).sum()), "incorrect": int((np.array(margins) < -1.e-8).sum()),
            "ties": int((np.abs(margins) <= 1.e-8).sum()),
            "mean": {
                m: np.mean([r["scores"][k][m] for r in rows], axis=0).tolist() for m in rows[0]["scores"][k]
            },
        }
    comparisons = [("base_" + key, "sft_" + key) for key in CONDITIONS]
    for net in MODELS:
        comparisons.extend([(net + "_blind", net + "_" + key) for key in ("profile", "matched", "swapped")])
        comparisons.extend([("static", net + "_blind"), (net + "_swapped", net + "_matched")])
    for first, second in comparisons:
        result["paired"][first + "_to_" + second] = {
            metric: paired_effect([
                (r["actor"], r["scores"][first][metric], r["scores"][second][metric]) for r in rows
            ]) for metric in ("surface_error", "velocity_error", "travel", "other_minus_own", "extent_error", "strain_p95")
        }
    return result


def score(data, inputs, output):
    sources = json.loads(SOURCES.read_text())
    index = json.loads((data / "films/index.json").read_text())
    decoded = {k: predictions(inputs / (k + ".jsonl"), sources) for k in MODELS}
    rows = []
    for src, entry in zip(sources, index, strict=True):
        uid = src["name"]
        path = data / "reference" / (uid + ".npz")
        if src["sha256"] != entry["source"] or uid != entry["name"] or digest(path) != entry["reference"]:
            raise ValueError("Wrong target version")
        with np.load(path) as source:
            mesh = dict(source)
        rows.extend(score_one(mesh, decoded, uid, action) for action in (0, 1))
    if len(rows) != 48:
        raise ValueError("Expected both actions of all 24 actors")
    summary = {
        "all": summarize(rows), "fish": summarize([r for r in rows if r["fish"]]),
        "other": summarize([r for r in rows if not r["fish"]]),
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    with (output / "rows.jsonl").open("x") as f:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    score(args.data, args.inputs, args.output)
