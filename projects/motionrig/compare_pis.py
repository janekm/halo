"""Run upstream PIS on the identical proposal and pose-only animation from eval_video_fit.

Use the PIS checkout at fcbc7e8eaafba5f041ab379f7f8eccdcd25851f5 and its scripts directory on PYTHONPATH.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from pygltflib import GLTF2

from .eval_video_fit import _measure, _reference, _surface
from .kinematics import topological_order
from .mocap_retarget import _quat_to_mat, _read_accessor
from .schema import REST_HEIGHT
from .video_fit import Animation, shared_vertices

logger = logging.getLogger(__name__)


def load_animation(path: Path) -> tuple[Animation, np.ndarray]:
    """Read MotionRig rotation and root translation tracks back from the exported GLB."""
    gltf = GLTF2().load(str(path))
    blob = gltf.binary_blob()
    joints = gltf.skins[0].joints
    parents = np.full(len(joints), -1, dtype=int)
    pivots = np.zeros((len(joints), 3))
    for index, node in enumerate(joints):
        for child in gltf.nodes[node].children or []:
            parents[joints.index(child)] = index
    order, valid = topological_order(parents)
    if not valid:
        raise ValueError("Expected a single rooted skin")
    for joint in order:
        pivots[joint] = gltf.nodes[joints[joint]].translation
        if parents[joint] >= 0:
            pivots[joint] += pivots[parents[joint]]
    tracks = gltf.animations[0]
    rotations = {}
    for channel in tracks.channels:
        values = _read_accessor(gltf, blob, tracks.samplers[channel.sampler].output)
        joint = joints.index(channel.target.node)
        if channel.target.path == "rotation":
            rotations[joint] = np.stack([_quat_to_mat(q) for q in values])
        elif channel.target.path == "translation" and joint == order[0]:
            roots = values
        else:
            raise ValueError("Expected local rotations and a single root translation channel")
    for joint in order[1:]:
        rotations[joint] = rotations[parents[joint]] @ rotations[joint]
    attributes = gltf.meshes[0].primitives[0].attributes
    indices = _read_accessor(gltf, blob, attributes.JOINTS_0).astype(int)
    weights = _read_accessor(gltf, blob, attributes.WEIGHTS_0)
    axes = [0, 2, 1]
    world = np.stack([rotations[j] for j in range(len(joints))], axis=1)
    animation = Animation(
        pivots[:, axes] * (REST_HEIGHT / 1.7) + [500, 500, 0],
        indices,
        weights,
        world[:, :, axes][:, :, :, axes],
        roots[:, axes] * (REST_HEIGHT / 1.7) + [500, 500, 0],
    )
    return animation, parents


def refine_pis(vertices, faces, parents, pose, device, *, weld=False):
    """Keep the four largest influences and optionally share exact rest positions."""
    if weld:
        vertices, faces, pose, remap = shared_vertices(vertices, faces, pose)
    else:
        remap = np.arange(len(vertices))
    order, _ = topological_order(parents)
    inverse = np.argsort(order)
    dense = np.zeros((len(vertices), len(parents)))
    np.add.at(dense, (np.arange(len(vertices))[:, None], pose.indices), pose.weights)
    center = (vertices.max(0) + vertices.min(0)) / 2
    scale = float(np.ptp(vertices, axis=0).max())
    # Only PIS runs require the external research checkout.
    refiner = import_module("rebuttal_2026.pis_rebuttal_core").PISRefiner(
        torch.tensor((vertices - center) / scale, device=device, dtype=torch.float32),
        torch.tensor(faces, device=device, dtype=torch.long),
        torch.tensor((pose.pivots[order] - center) / scale, device=device, dtype=torch.float32),
        torch.tensor([-1, *inverse[parents[order[1:]]]], device=device, dtype=torch.long),
        torch.tensor(dense[:, order], device=device, dtype=torch.float32),
    )
    weights = refiner.refine(n_iterations=500, warmup=50).weights.cpu().numpy()[:, inverse]
    indices = np.argsort(-weights, axis=1)[:, :4]
    weights = np.take_along_axis(weights, indices, axis=1)
    weights /= weights.sum(axis=1, keepdims=True)
    return replace(pose, indices=indices[remap], weights=weights[remap])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--meshes", type=Path, required=True)
    parser.add_argument("--video-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--weld", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    records = []
    existing = {r["id"]: r for r in json.loads((args.video_results / "results.json").read_text())}
    for row in load_from_disk(str(args.dataset)):
        if row["task_type"] != "video_to_rig_anim" or not existing[row["id"]]["eligible"]:
            continue
        uid = row["char_uuid"]
        with np.load(args.meshes / f"{uid}.npz", allow_pickle=False) as archive:
            mesh = dict(archive)
        vertices, faces = mesh["vertices"], mesh["faces"]
        pose, parents = load_animation(args.video_results / f"{uid}-pose_only.glb")
        target = _reference(mesh, json.loads(row["eval_meta"]))
        replay = _measure(vertices, faces, target, _surface(vertices, parents, pose))
        np.testing.assert_allclose(
            replay["surface_error"], existing[row["id"]]["pose_only"]["surface_error"], atol=1e-6
        )
        pose = refine_pis(vertices, faces, parents, pose, args.device, weld=args.weld)
        measures = _measure(vertices, faces, target, _surface(vertices, parents, pose))
        records.append({"id": row["id"], "pis": measures, "shared_positions": args.weld, "pose_only_replay": replay})
        args.output.write_text(json.dumps(records, indent=2) + "\n")
        logger.info("%s %s", uid, measures)


if __name__ == "__main__":
    main()
