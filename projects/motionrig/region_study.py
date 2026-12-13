"""Cross-action tests with and without rest-derived colour patches."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .animal_transfer import edge_fidelity
from .compare_pis import refine_pis
from .eval_video_fit import _measure, _surface
from .native_films import CENTER, check, pair
from .native_score import completions
from .paired_report import paired_effect
from .region_video import observations, paint, register_patches, render_panels
from .rig_import import align_rig
from .specialist_video import transfer
from .video_fit import condition_skin, refine_animation

logger = logging.getLogger(__name__)
CONDITIONS = ("mono", "marked", "registered")
OUTPUTS = ("pose", "skin", "transfer", "joint", "pis", "pis_shared")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(actors, source, output, group):
    """Write only rest data, camera scale and the visible, quantized RGB films."""
    output.mkdir(parents=True, exist_ok=True)
    index = []
    for row in actors:
        name, pack = row["name"], row["pack"]
        mesh, target, zoom = pair(source / pack / group / name, pack)
        v, f = mesh["vertices"], mesh["faces"]
        painted = paint(v, f)
        rgb = np.stack([render_panels((y - CENTER) * zoom + CENTER, f, painted) for y in target])
        dest = output / f"{name}.npz"
        np.savez_compressed(dest, vertices=v, faces=f, zoom=zoom, rgb=rgb)
        index.append({"name": name, "pack": pack, "sha256": digest(dest)})
        logger.info("Rendered %s", name)
    (output / "index.json").write_text(json.dumps(index, indent=2) + "\n")


def solve(v, f, parents, start, observations_pair, condition, device, pis):
    """Learn on one action, change the pose on the other and keep bind data fixed."""
    marked = condition != "mono"

    def refine(initial, tracks, fit_rig):
        return refine_animation(
            v, f, parents, initial, None, parts=tracks, part_weight=4. if marked else 0.,
            fit_rig=fit_rig, device=device,
        )

    def animate(rig, pose):
        return replace(rig, rotations=pose.rotations, roots=pose.roots)

    pose, skin, joint = [], [], []
    for initial, tracks in zip(start, observations_pair, strict=True):
        if condition == "registered":
            initial = register_patches(v, f, parents, initial, tracks, device=device)
        base = refine(initial, tracks, False)
        pose.append(base)
        skin.append(condition_skin(v, f, parents, base, device=device))
        both = refine(initial, tracks, True)
        joint.append(condition_skin(v, f, parents, both, device=device))

    for a in (0, 1):
        # The second clip may change rotations and root only. Initialize it from
        # its own fit. Never retarget the source clip's keyframes to the query.
        transfer_rig = animate(joint[1 - a], pose[a])
        other = refine(transfer_rig, observations_pair[a], False)
        outputs = {
            "pose": pose[a], "skin": animate(skin[1 - a], pose[a]), "transfer": other, "joint": joint[a],
            **{key: animate(value, pose[a]) for key, value in pis.items()},
        }
        if set(outputs) != set(OUTPUTS):
            raise ValueError("Missing a rig control")
        yield {key: _surface(v, parents, motion) for key, motion in outputs.items()}


def freeze(index, images, predictions, rigs, output, device):
    texts = completions(predictions, [r["name"] for r in index]) if predictions else {}
    output.mkdir(exist_ok=True, parents=True)
    with (output / "freeze.jsonl").open("x") as log:
        for row in index:
            name = row["name"]
            path = images / f"{name}.npz"
            if digest(path) != row["sha256"]:
                raise ValueError("Rest mesh or RGB panels changed")
            with np.load(path) as data:
                v, f, zoom, rgb = (data[k] for k in ("vertices", "faces", "zoom", "rgb"))
            rig = rigs / row["pack"] / "42" / f"{name}.glb"
            raw, parents = align_rig(rig, v)
            painted = paint(v, f)
            v = (v - CENTER) * zoom + CENTER
            skin = replace(raw, roots=(raw.roots - CENTER) * zoom + CENTER, pivots=(raw.pivots - CENTER) * zoom + CENTER)
            pis = {
                "pis": refine_pis(v, f, parents, skin, device),
                "pis_shared": refine_pis(v, f, parents, skin, device, weld=True),
            }
            starts = {"neutral": [skin, skin]}
            valid = []
            if texts:
                starts["sft"] = []
                for a in (0, 1):
                    fitted = transfer(v, skin, parents, texts[name, a])
                    valid.append(fitted is not None)
                    starts["sft"].append(fitted[0] if fitted is not None else skin)
            surface = [{}, {}]
            for kind in CONDITIONS:
                obs = [observations(film, painted, kind != "mono") for film in rgb]
                for init, start in starts.items():
                    for a, result in enumerate(solve(v, f, parents, start, obs, kind, device, pis)):
                        for k, x in result.items():
                            if not np.isfinite(x).all():
                                raise ValueError("Nonfinite prediction")
                            surface[a][f"{init}_{kind}_{k}"] = ((x - CENTER) / zoom + CENTER).astype("f")
            for a, methods in enumerate(surface):
                dest = output / f"{name}-{a}.npz"
                np.savez(dest, **methods)
                info = {
                    "actor": name, "pack": row["pack"], "action": a, "rig_sha256": digest(rig),
                    "sft_valid": valid[a] if valid else None, "sha256": digest(dest),
                }
                log.write(json.dumps(info) + "\n")
            log.flush()
            logger.info("Frozen %s", name)


def summarize(records, index):
    expected = {(r["name"], a) for r in index for a in (0, 1)}
    if len(records) != len(expected) or {(r["actor"], r["action"]) for r in records} != expected:
        raise ValueError("Missing or duplicate study actions")
    starts = ("neutral", "sft") if records[0]["sft_valid"] is not None else ("neutral",)
    required = {f"{s}_{k}_{o}" for s in starts for k in CONDITIONS for o in OUTPUTS}
    if any(set(r["methods"]) != required for r in records):
        raise ValueError("Incomplete method set")
    pairs = []
    for init in starts:
        for output in ("pose", "joint", "transfer"):
            for first, last in (("mono", "marked"), ("marked", "registered")):
                pairs.append((f"{init}_{first}_{output}", f"{init}_{last}_{output}"))
        for kind in CONDITIONS:
            name = f"{init}_{kind}_"
            for output in ("skin", "transfer", "joint"):
                pairs.append((name + "pose", name + output))
            for baseline in ("pis", "pis_shared"):
                pairs.append((name + baseline, name + "skin"))
    if len(starts) > 1:
        for kind in CONDITIONS:
            for output in ("pose", "joint", "transfer"):
                pairs.append((f"neutral_{kind}_{output}", f"sft_{kind}_{output}"))
    return {
        f"{a}_to_{b}": {
            k: paired_effect([(r["actor"], r["methods"][a][k], r["methods"][b][k]) for r in records])
            for k in records[0]["methods"][a]
        } for a, b in pairs
    }


def score(index, source, frozen, output, group):
    rows = [json.loads(line) for line in (frozen / "freeze.jsonl").read_text().splitlines()]
    if len(rows) != 2 * len(index):
        raise ValueError("Expected two solutions per actor")
    actions = {(r["actor"], r["action"]): r for r in rows}
    output.mkdir(exist_ok=True, parents=True)
    records = []
    with (output / "rows.jsonl").open("x") as stream:
        for row in index:
            name = row["name"]
            mesh, target, _ = pair(source / row["pack"] / group / name, row["pack"])
            v, f = mesh["vertices"], mesh["faces"]
            for a in (0, 1):
                item = actions[name, a]
                path = frozen / f"{name}-{a}.npz"
                if digest(path) != item["sha256"]:
                    raise ValueError("Motion modified after fitting")
                methods = {}
                with np.load(path) as motions:
                    for key, x in motions.items():
                        methods[key] = {
                            **_measure(v, f, target[a], x),
                            "edge_error_p95": edge_fidelity(v, f, target[a], x),
                        }
                records.append({**item, "methods": methods})
                stream.write(json.dumps(records[-1], allow_nan=False) + "\n")
            logger.info("Scored %s", name)
    report = summarize(records, index)
    (output / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "freeze", "score"))
    for key in ("index", "output", "rigs", "predictions", "source", "frozen"):
        parser.add_argument("--" + key, type=Path, required=key in ("index", "output"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--group", choices=("holdout", "dev"), default="holdout")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.set_num_threads(2)
    index = json.loads(args.index.read_text())
    check(index, args.group)
    if args.stage == "prepare" and args.source:
        prepare(index, args.source, args.output, args.group)
    elif args.stage == "freeze" and args.rigs and (args.group == "dev" or args.predictions):
        freeze(index, args.index.parent, args.predictions, args.rigs, args.output, args.device)
    elif args.stage == "score" and args.source and args.frozen:
        score(index, args.source, args.frozen, args.output, args.group)
    else:
        parser.error("Missing path for selected stage")


if __name__ == "__main__":
    main()
