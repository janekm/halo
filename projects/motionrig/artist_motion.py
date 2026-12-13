"""Evaluate four-weight skins between calibration poses on CodePawl GLBs with artist weights."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from pygltflib import GLTF2

from .compare_pis import refine_pis
from .eval_video_fit import _measure
from .kinematics import compute_proximity_skinning_weights, skin_vertices_lbs, topological_order
from .mocap_retarget import _quat_to_mat, _read_accessor
from .video_fit import Animation, condition_skin

logger = logging.getLogger(__name__)


def load_clip(path, count=25):
    """Read native joint transforms, retaining translations on non-root nodes."""
    gltf = GLTF2().load(str(path))
    blob = gltf.binary_blob()
    skin, clip = gltf.skins[0], gltf.animations[0]

    def read(index):
        return _read_accessor(gltf, blob, index)

    joints = skin.joints
    parents = np.full(len(joints), -1, dtype=int)
    vertices, faces, ids, weights = [], [], [], []
    for node in gltf.nodes:
        if node.skin != 0:
            continue
        for prim in gltf.meshes[node.mesh].primitives:
            attr = prim.attributes
            faces.append(read(prim.indices).reshape(-1, 3).astype(int) + sum(map(len, vertices)))
            vertices.append(read(attr.POSITION))
            ids.append(read(attr.JOINTS_0).astype(int))
            weights.append(read(attr.WEIGHTS_0))
    inverse = read(skin.inverseBindMatrices).reshape(-1, 4, 4).transpose(0, 2, 1)
    bind = np.linalg.inv(inverse)
    local = np.tile(np.eye(4), (count, len(joints), 1, 1))
    for i, node_index in enumerate(joints):
        node = gltf.nodes[node_index]
        if node.matrix or (node.scale and not np.allclose(node.scale, 1)):
            raise ValueError("Expected rigid TRS joints")
        for child in node.children or []:
            parents[joints.index(child)] = i
        local[:, i, :3, :3] = _quat_to_mat(node.rotation or [0, 0, 0, 1])
        local[:, i, :3, 3] = node.translation or [0, 0, 0]
    order, valid = topological_order(parents)
    if not valid:
        raise ValueError("Invalid rig")
    rest = local[0].copy()
    for j in order[1:]:
        rest[j] = rest[parents[j]] @ rest[j]
    np.testing.assert_allclose(rest, bind, atol=1e-5)
    times = read(clip.samplers[0].input)
    sample = np.linspace(0, len(times) - 1, count).round().astype(int)
    if len(np.unique(sample)) != count:
        raise ValueError("Too few animation frames")
    for channel in clip.channels:
        sampler = clip.samplers[channel.sampler]
        np.testing.assert_allclose(read(sampler.input), times)
        j = joints.index(channel.target.node)
        values = read(sampler.output)[sample]
        if channel.target.path == "rotation":
            local[:, j, :3, :3] = np.stack([_quat_to_mat(q) for q in values])
        elif channel.target.path == "translation":
            local[:, j, :3, 3] = values
        else:
            raise ValueError("Expected only rotation and translation tracks")
    for j in order[1:]:
        local[:, j] = local[:, parents[j]] @ local[:, j]
    transform = local @ inverse
    axes = [0, 2, 1]
    artist = Animation(
        bind[:, axes, 3] * 1000,
        np.vstack(ids),
        np.vstack(weights),
        transform[:, :, axes, :3][:, :, :, axes],
        local[:, order[0], axes, 3] * 1000,
    )
    return np.vstack(vertices)[:, axes] * 1000, np.vstack(faces), parents, artist, transform[:, :, axes, 3] * 1000


def surface(vertices, skin, translations, frames):
    return np.stack(
        [
            skin_vertices_lbs(vertices, skin.indices, skin.weights, r, t)
            for r, t in zip(skin.rotations[frames], translations[frames], strict=True)
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-skins", type=Path)
    args = parser.parse_args()
    if args.save_skins:
        args.save_skins.mkdir(exist_ok=True, parents=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.set_num_threads(2)
    results = []
    calibrate = slice(None, None, 2)
    evaluate = slice(1, None, 2)
    for path in args.clips:
        vertices, faces, parents, artist, translations = load_clip(path)
        indices, weights = compute_proximity_skinning_weights(vertices, artist.pivots, parents)
        prior = replace(artist, indices=indices, weights=weights)
        if not results:
            identity = vertices, faces, parents, artist.pivots
            pis = refine_pis(vertices, faces, parents, prior, "cpu")
            welded = refine_pis(vertices, faces, parents, prior, "cpu", weld=True)
        else:
            for src, ref in zip((vertices, faces, parents, artist.pivots), identity, strict=True):
                np.testing.assert_allclose(src, ref, atol=1e-5)
        motion = replace(prior, rotations=prior.rotations[calibrate], roots=prior.roots[calibrate])
        fit = condition_skin(vertices, faces, parents, motion, device="cpu", translations=translations[calibrate])
        if not results:
            transfer = fit
        target = surface(vertices, artist, translations, evaluate)
        record = {"clip": path.name}
        for name, skin in (
            ("proximity", prior),
            ("pis", pis),
            ("pis_shared", welded),
            ("motion", fit),
            ("first_clip", transfer),
            ("artist", artist),
        ):
            pred = surface(
                vertices, replace(prior, indices=skin.indices, weights=skin.weights), translations, evaluate
            )
            if args.save_skins:
                np.savez_compressed(
                    args.save_skins / f"{path.stem}-{name}.npz", indices=skin.indices, weights=skin.weights
                )
            record[name] = _measure(vertices, faces, target, pred)
        results.append(record)
        args.output.write_text(json.dumps(results, indent=2) + "\n")
        logger.info("%s", path.name)


if __name__ == "__main__":
    main()
