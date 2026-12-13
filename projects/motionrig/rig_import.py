"""Read uncompressed, four-influence GLB skins and transfer them by exact rest position."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pygltflib import GLTF2
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from .kinematics import topological_order
from .mocap_retarget import _read_accessor
from .schema import REST_HEIGHT
from .video_fit import Animation


@dataclass
class MeshSkin:
    vertices: np.ndarray
    faces: np.ndarray
    indices: np.ndarray
    weights: np.ndarray
    inverse: np.ndarray
    parents: np.ndarray
    joint_nodes: list[int]
    node_parents: np.ndarray


def node_ancestry(gltf):
    parents = np.full(len(gltf.nodes), -1, dtype=int)
    for i, node in enumerate(gltf.nodes):
        for child in node.children or ():
            if not 0 <= child < len(parents) or parents[child] >= 0:
                raise ValueError("Invalid hierarchy or shared node")
            parents[child] = i
    order, _ = topological_order(parents)
    if len(order) != len(parents):
        raise ValueError("Cyclic GLB hierarchy")
    return parents


def sample_transform(key, interpolation, times, x, y):
    """Evaluate an uncompressed glTF channel. A STEP changes value at the key itself."""
    if key not in {"translation", "rotation", "scale"} or interpolation not in {"STEP", "LINEAR"}:
        raise ValueError("Unsupported animation channel")
    if not len(x) or len(x) != len(y) or not np.isfinite(x).all() or np.any(np.diff(x) <= 0):
        raise ValueError("Expected distinct ordered transform keys")
    indices = np.searchsorted(x, times, side="right").clip(1, len(x)) - 1
    if interpolation == "STEP" or len(x) == 1 or np.array_equal(times, x[indices]):
        return y[indices]
    if key == "rotation":
        return Slerp(x, Rotation.from_quat(y))(times.clip(x[0], x[-1])).as_quat()
    return np.column_stack([np.interp(times, x, c) for c in y.T])


def world_matrices(gltf, parents, samples=1, overrides=None):
    """Compose column-major TRS matrices, including the armature's parent."""
    order, _ = topological_order(parents)
    world = np.tile(np.eye(4), (samples, len(parents), 1, 1))
    overrides = overrides or {}
    for j in order:
        node = gltf.nodes[j]
        if node.matrix:
            if any((j, key) in overrides for key in ("rotation", "translation", "scale")):
                raise ValueError("TRS track on a matrix node")
            world[:, j] = np.asarray(node.matrix).reshape(4, 4).T
        else:
            rotation = overrides.get((j, "rotation"), node.rotation or [0, 0, 0, 1])
            scale = np.asarray(overrides.get((j, "scale"), node.scale or [1, 1, 1]))
            world[:, j, :3, :3] = Rotation.from_quat(rotation).as_matrix() * scale[..., None, :]
            world[:, j, :3, 3] = overrides.get((j, "translation"), node.translation or [0, 0, 0])
        if parents[j] >= 0:
            world[:, j] = world[:, parents[j]] @ world[:, j]
    if not np.isfinite(world).all():
        raise ValueError("Nonfinite node transform")
    return world


def mesh_skin(gltf, *, skin_index=None):
    if skin_index is None and len(gltf.skins) != 1:
        raise ValueError("Expected one skin")
    if skin_index is None:
        skin_index = 0
    skin = gltf.skins[skin_index]
    joints = skin.joints
    ids = {n: i for i, n in enumerate(joints)}
    if not joints or len(ids) != len(joints):
        raise ValueError("Missing or repeated joints")
    node_parents = node_ancestry(gltf)
    parents = np.full(len(joints), -1, dtype=int)
    for i, n in enumerate(joints):
        p = node_parents[n]
        while p >= 0 and p not in ids:
            p = node_parents[p]
        if p >= 0:
            parents[i] = ids[p]
    blob = gltf.binary_blob()

    def read(accessor):
        return _read_accessor(gltf, blob, accessor)

    inverse = read(skin.inverseBindMatrices).reshape(len(joints), 4, 4).transpose(0, 2, 1)
    vertices, faces, influences, weights = [], [], [], []
    for node in gltf.nodes:
        if node.skin != skin_index:
            continue
        for prim in gltf.meshes[node.mesh].primitives:
            attr = prim.attributes
            if prim.mode != 4 or getattr(attr, "JOINTS_1", None) is not None:
                raise ValueError("Expected triangles with at most four joints per vertex")
            block = read(attr.POSITION)
            triangles = read(prim.indices).reshape(-1, 3).astype(int)
            if triangles.min() < 0 or triangles.max() >= len(block):
                raise ValueError("Triangle index outside mesh")
            faces.append(triangles + sum(map(len, vertices)))
            vertices.append(block)
            influences.append(read(attr.JOINTS_0).astype(int))
            weights.append(read(attr.WEIGHTS_0))
    indices, weight = np.concatenate(influences), np.concatenate(weights)
    if indices.min() < 0 or indices.max() >= len(joints) or indices.shape != weight.shape:
        raise ValueError("Invalid joint indices")
    sums = weight.sum(1, keepdims=True)
    if weight.min() < 0 or not np.allclose(sums, 1, atol=0.005):
        raise ValueError("Expected finite, normalized skin weights")
    return MeshSkin(np.concatenate(vertices), np.concatenate(faces), indices, weight / sums, inverse,
                    parents, joints, node_parents)


def canonical(points):
    return points[..., [0, 2, 1]] * (REST_HEIGHT / 1.7) + [500, 500, 0]


def align_rig(path: Path, vertices: np.ndarray, *, frames: int = 6, tolerance: float = 0.01):
    """Map an exported skin back to input vertices without consulting reference joints.

    Blender can reorder vertices and split normal seams. Average any influences
    at the same exported position and share them across duplicate input vertices.
    Reject any geometric change beyond the round-trip tolerance, in box units.
    """
    gltf = GLTF2().load(str(path))
    skin = mesh_skin(gltf)
    order, valid = topological_order(skin.parents)
    if not valid or frames < 1:
        raise ValueError("Expected one rooted rig and a positive frame count")
    world = world_matrices(gltf, skin.node_parents)[0, skin.joint_nodes]
    transforms = world @ skin.inverse
    bind = transforms.mean(0)
    if not np.allclose(transforms, bind, atol=2e-5):
        raise ValueError("Joints are not at bind pose")
    pivots = canonical(world[:, :3, 3])
    positions = canonical(skin.vertices @ bind[:3, :3].T + bind[:3, 3])
    unique, remap = np.unique(positions, axis=0, return_inverse=True)
    remap = remap.reshape(-1)
    tree = cKDTree(unique)
    error, match = tree.query(vertices)
    back_error, _ = cKDTree(vertices).query(unique)
    if max(error.max(), back_error.max()) > tolerance:
        raise ValueError(f"Different input geometry ({error.max():.6g}, {back_error.max():.6g})")
    dense = np.zeros((len(unique), len(order)))
    np.add.at(dense, (remap[:, None], skin.indices), skin.weights)
    indices = np.argsort(-dense, axis=1, kind="stable")[:, :4]
    weights = np.take_along_axis(dense, indices, axis=1)
    weights /= weights.sum(1, keepdims=True)
    motion = Animation(
        pivots, indices[match], weights[match], np.tile(np.eye(3), (frames, len(order), 1, 1)),
        np.tile(pivots[order[0]], (frames, 1)),
    )
    return motion, skin.parents
