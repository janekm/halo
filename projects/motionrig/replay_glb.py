"""Check exported MotionRig GLBs with local quaternion interpolation and actual inverse binds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pygltflib import GLTF2

from .kinematics import topological_order
from .mocap_retarget import _quat_to_mat, _read_accessor, _slerp
from .schema import REST_HEIGHT


def replay(path: Path, subdivisions: int = 1):
    """Return the rest mesh, faces, sample times and surface positions in canonical coordinates."""
    if subdivisions < 1:
        raise ValueError("Expected positive subdivisions")
    gltf = GLTF2().load(str(path))
    blob = gltf.binary_blob()
    skin = gltf.skins[0]
    primitive = gltf.meshes[0].primitives[0]
    attributes = primitive.attributes
    tracks = gltf.animations[0]

    def read(index):
        return _read_accessor(gltf, blob, index)

    vertices = read(attributes.POSITION)
    faces = read(primitive.indices).reshape(-1, 3).astype(int)
    indices = read(attributes.JOINTS_0).astype(int)
    weights = read(attributes.WEIGHTS_0)
    np.testing.assert_allclose(weights.sum(1), 1, atol=1e-6)
    inverse = read(skin.inverseBindMatrices).reshape(-1, 4, 4).transpose(0, 2, 1)
    parents = np.full(len(skin.joints), -1, dtype=int)
    for i, node in enumerate(skin.joints):
        for child in gltf.nodes[node].children or []:
            parents[skin.joints.index(child)] = i
    order, valid = topological_order(parents)
    if not valid:
        raise ValueError("Expected a single rooted rig")
    times = read(tracks.samplers[0].input)
    if not np.all(np.diff(times) > 0):
        raise ValueError("Expected increasing GLB times")
    sample = np.linspace(0, len(times) - 1, (len(times) - 1) * subdivisions + 1)
    left = np.minimum(sample.astype(int), len(times) - 2)
    alpha = sample - left
    local = np.tile(np.eye(4), (len(sample), len(parents), 1, 1))
    local[:, :, :3, 3] = [gltf.nodes[node].translation for node in skin.joints]
    for channel in tracks.channels:
        joint = skin.joints.index(channel.target.node)
        sampler = tracks.samplers[channel.sampler]
        np.testing.assert_array_equal(times, read(sampler.input))
        values = read(sampler.output)
        if sampler.interpolation != "LINEAR":
            raise ValueError("Expected synchronized LINEAR channels")
        if channel.target.path == "rotation":
            local[:, joint, :3, :3] = [
                _quat_to_mat(_slerp(values[i], values[i + 1], t)) for i, t in zip(left, alpha, strict=True)
            ]
        elif channel.target.path == "translation":
            local[:, joint, :3, 3] = values[left] * (1 - alpha[:, None]) + values[left + 1] * alpha[:, None]
        else:
            raise ValueError("Unexpected animation channel")
    for j in order[1:]:
        local[:, j] = local[:, parents[j]] @ local[:, j]
    transforms = (local @ inverse)[:, :, :3, :]
    homogeneous = np.column_stack((vertices, np.ones(len(vertices))))
    surface = np.zeros((len(sample), len(vertices), 3))
    for idx, w in zip(indices.T, weights.T, strict=True):
        surface += np.einsum("fvij,vj->fvi", transforms[:, idx], homogeneous) * w[:, None]

    def canonical(x):
        return x[..., [0, 2, 1]] * (REST_HEIGHT / 1.7) + [500, 500, 0]

    return canonical(vertices), faces, times[left] * (1 - alpha) + times[left + 1] * alpha, canonical(surface)


def edge_strain(vertices, faces, points):
    edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    u, v = edges.T
    rest = np.linalg.norm(vertices[u] - vertices[v], axis=-1)
    live = rest > 1e-4
    animated = np.linalg.norm(points[:, u[live]] - points[:, v[live]], axis=-1)
    return np.abs(animated / rest[live] - 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = []
    for path in sorted(args.directory.glob("*.glb")):
        vertices, faces, times, points = replay(path, subdivisions=8)
        strain = edge_strain(vertices, faces, points)
        between = np.arange(len(times)) % 8 != 0
        _, first, remap = np.unique(vertices, axis=0, return_index=True, return_inverse=True)
        gap = np.linalg.norm(points - points[:, first[remap.reshape(-1)]], axis=-1)
        records.append(
            {
                "file": path.name,
                "seam_max": float(gap.max() / np.ptp(vertices[:, 2])),
                "key_p95": float(np.percentile(strain[~between], 95)),
                "intermediate_p95": float(np.percentile(strain[between], 95)),
                "max_frame_p95": float(np.percentile(strain, 95, axis=1).max()),
            }
        )
    if not records:
        raise ValueError("Missing exported GLBs")
    args.output.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
