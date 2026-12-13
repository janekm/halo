"""Does a skin learned from the first half of a film help its second half?

This control uses only bare-mesh proposals and two views of the object in
motion. No language model sees the complete film. All second-half variants
share the same rigid pose fit on the unmodified proposal.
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
from datasets import load_from_disk

from .animal_transfer import edge_fidelity
from .compare_pis import refine_pis
from .eval_video_fit import _measure, _reference, _surface
from .paired_report import paired_effect
from .raster import rasterize_orthographic, silhouette_iou
from .rig_import import align_rig
from .specialist_skin import random_directions
from .specialist_video import SEEDS, geometry
from .trajectory_skin import trajectory_skin
from .verifier import chamfer_j2j
from .video_fit import condition_skin, film_masks, refine_animation

logger = logging.getLogger(__name__)


def split_film(film):
    width, height = film.size
    if width != 3 * height or height % 2:
        raise ValueError("Expected six paired views")
    return film.crop((0, 0, width // 2, height)), film.crop((width // 2, 0, width, height))


def ranking_cost(vertices, faces, parents, pose, film):
    masks = film_masks(film, 3)
    surface = _surface(vertices, parents, pose)
    scores = []
    for panels, view in zip(masks, ("front", "side"), strict=True):
        for image, points in zip(panels, surface, strict=True):
            if image.any():
                _, visible = rasterize_orthographic(points, faces, view=view, size=len(image), shaded=False)
                visible[4:21, 4:85] = False
                scores.append(silhouette_iou(visible, image))
    strain = _measure(vertices, faces, surface, surface)["strain_p95"]
    return float(1 - np.mean(scores) + .10 * strain)


def calibrate(vertices, faces, first, rig, device, seed):
    raw, parents = align_rig(rig, vertices, frames=3)
    pose = refine_animation(vertices, faces, parents, raw, first, device=device, fit_rig=False)
    random = random_directions(pose, parents, seed)
    candidates = {
        "raw": raw, "pis": refine_pis(vertices, faces, parents, raw, device),
        "pis_shared": refine_pis(vertices, faces, parents, raw, device, weld=True),
        "random": condition_skin(vertices, faces, parents, random, device=device),
        "motion": condition_skin(vertices, faces, parents, pose, device=device),
        "joint": trajectory_skin(vertices, faces, parents, pose, device=device),
    }
    return parents, candidates, ranking_cost(vertices, faces, parents, pose, first)


def choose(proposals):
    pivots = [q[1]["raw"].pivots for q in proposals]
    costs = [sum(chamfer_j2j(a, b) for b in pivots) for a in pivots]
    return int(np.argmin(costs)), int(np.argmin([q[2] for q in proposals]))


def animate(vertices, faces, second, proposal, device):
    parents, candidates, _ = proposal
    frozen = refine_animation(vertices, faces, parents, candidates["raw"], second, device=device, fit_rig=False)
    return {k: replace(a, rotations=frozen.rotations, roots=frozen.roots) for k, a in candidates.items()}


def evaluate(proposals, motions, target, mesh):
    rows = []
    v, f = mesh["vertices"], mesh["faces"]
    for seed, (parents, _, cost), poses in zip(SEEDS, proposals, motions, strict=True):
        scores = {}
        for name, pose in poses.items():
            surface = _surface(v, parents, pose)
            metrics = _measure(v, f, target, surface)
            metrics["edge_error_p95"] = edge_fidelity(v, f, target, surface)
            scores[name] = {**metrics, **geometry(pose.pivots, parents, mesh)}
        rows.append({"seed": seed, "cost": cost, "scores": scores})
    return rows


def report(rows):
    if (
        len({r["id"] for r in rows}) != 48 or len(rows) != 48
        or any([t["seed"] for t in r["trials"]] != list(SEEDS) for r in rows)
    ):
        raise ValueError("Expected 48 complete sets of three proposals")
    pairs = {}
    for name in ("raw", "pis", "pis_shared", "random", "joint"):
        pairs[name + "_to_motion"] = [
            (r["id"], t["scores"][name], t["scores"]["motion"]) for r in rows for t in r["trials"]
        ]
    for a, b in (("raw", "raw"), ("motion", "motion"), ("raw", "joint")):
        pairs[f"medoid_{a}_to_ranked_{b}"] = [
            (r["id"], r["trials"][r["medoid"]]["scores"][a], r["trials"][r["ranked"]]["scores"][b]) for r in rows
        ]
    return {
        k: {m: paired_effect([(uid, a[m], b[m]) for uid, a, b in examples]) for m in examples[0][1]}
        for k, examples in pairs.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("dataset", "meshes", "rigs", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    with (args.output / "rows.jsonl").open("x") as stream:
        for row in load_from_disk(str(args.dataset)):
            first, second = split_film(row["images"][1])
            uid = row["char_uuid"]
            with np.load(args.meshes / f"{uid}.npz") as mesh:
                v, f = mesh["vertices"], mesh["faces"]
                files = [args.rigs / str(seed) / f"{uid}.glb" for seed in SEEDS]
                proposals = [
                    calibrate(v, f, first, file, args.device, seed) for file, seed in zip(files, SEEDS, strict=True)
                ]
                medoid, ranked = choose(proposals)
                motions = [animate(v, f, second, q, args.device) for q in proposals]
                target = _reference(mesh, json.loads(row["eval_meta"]))[3:]
                trials = evaluate(proposals, motions, target, mesh)
                record = {
                    "id": row["id"], "medoid": medoid, "ranked": ranked, "trials": trials,
                    "rig_sha256": [hashlib.sha256(file.read_bytes()).hexdigest() for file in files],
                }
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            rows.append(record)
            logger.info("scored %d %s", len(rows), uid)
    (args.output / "summary.json").write_text(json.dumps(report(rows), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
