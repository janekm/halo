"""Compare four-weight refiners at identical specialist pivots, rotations and roots."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from scipy.spatial.transform import Rotation

from .compare_pis import refine_pis
from .eval_video_fit import _measure, _reference, _surface
from .kinematics import topological_order
from .paired_report import paired_effect
from .rig_import import align_rig
from .specialist_video import SEEDS, transfer
from .video_fit import condition_skin, refine_animation

logger = logging.getLogger(__name__)


def random_directions(pose, parents, seed):
    """Preserve each local angular magnitude, change only its axis for skin calibration."""
    order, valid = topological_order(parents)
    if not valid:
        raise ValueError("Expected a tree")
    rng = np.random.default_rng(seed)
    r = pose.rotations.copy()
    for j in order[1:]:
        relative = pose.rotations[:, parents[j]].transpose(0, 2, 1) @ pose.rotations[:, j]
        angle = Rotation.from_matrix(relative).magnitude()
        axis = rng.normal(size=(len(r), 3))
        axis /= np.linalg.norm(axis, axis=1, keepdims=True)
        r[:, j] = r[:, parents[j]] @ Rotation.from_rotvec(axis * angle[:, None]).as_matrix()
    return replace(pose, rotations=r)


def variants(vertices, faces, parents, fixed, seed, device):
    probe = random_directions(fixed, parents, seed)
    random_skin = condition_skin(vertices, faces, parents, probe, device=device)
    return {
        "tokenrig": fixed,
        "pis": refine_pis(vertices, faces, parents, fixed, device),
        "pis_shared": refine_pis(vertices, faces, parents, fixed, device, weld=True),
        "random_axis": replace(fixed, indices=random_skin.indices, weights=random_skin.weights),
        "trajectory": condition_skin(vertices, faces, parents, fixed, device=device),
    }


def summarize(rows):
    ids = {(r["id"], r["seed"]) for r in rows}
    if len(rows) != 144 or len(ids) != len(rows) or ids != {(r["id"], s) for r in rows for s in SEEDS}:
        raise ValueError("Incomplete or duplicate comparisons")
    return {
        method: {
            k: paired_effect([(r["id"], r[method][k], r["trajectory"][k]) for r in rows])
            for k in rows[0]["trajectory"]
        }
        for method in ("tokenrig", "pis", "pis_shared", "random_axis")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("dataset", "meshes", "predictions", "rigs", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.output.mkdir(exist_ok=True, parents=True)
    lines = (args.predictions / "sft-predictions.jsonl").read_text().splitlines()
    texts = {(r["id"], r["seed"]): r["raw_output"] for r in map(json.loads, lines)}
    if len(texts) != len(lines):
        raise ValueError("Duplicate predictions")
    rows = []
    with (args.output / "rows.jsonl").open("x") as log:
        for row in load_from_disk(str(args.dataset)):
            uid = row["char_uuid"]
            with np.load(args.meshes / f"{uid}.npz") as mesh:
                vertices, faces = mesh["vertices"], mesh["faces"]
                for seed in SEEDS:
                    skin, parents = align_rig(args.rigs / str(seed) / f"{uid}.glb", vertices)
                    start = transfer(vertices, skin, parents, texts[row["id"], seed])
                    pose = refine_animation(
                        vertices, faces, parents, skin if start is None else start[0],
                        row["images"][1], device=args.device, fit_rig=False,
                    )
                    outputs = variants(vertices, faces, parents, pose, seed, args.device)
                    target = _reference(mesh, json.loads(row["eval_meta"]))
                    record = {"id": row["id"], "seed": seed, "fallback": start is None}
                    for name, result in outputs.items():
                        surface = _surface(vertices, parents, result)
                        record[name] = _measure(vertices, faces, target, surface)
                    log.write(json.dumps(record, allow_nan=False) + "\n")
                    log.flush()
                    rows.append(record)
                    logger.info("scored %d %s %d", len(rows), uid, seed)
    (args.output / "summary.json").write_text(json.dumps(summarize(rows), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
