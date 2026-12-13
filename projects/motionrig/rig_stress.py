"""Measure deformation away from the distribution used in the artist-rig benchmark.

Use double precision, an independent kinematic implementation, smooth large
rotations and an area-weighted statistic. Zero length seams are audited
separately, including vertices touching only at a point.
"""

from __future__ import annotations

import hashlib

import numpy as np
from scipy.spatial.transform import Rotation

from .motion_skinning import bind_translations


def sweep(uid, count, frames=64):
    """Per-link random axes, speeds and phases with amplitudes from .5 to 1.05 rad."""
    seed = int.from_bytes(hashlib.sha256(f"large/2026/{uid}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    phase = rng.uniform(-np.pi, np.pi, count)
    speed = rng.uniform(.5, 2., count)
    amplitude = rng.uniform(.5, 1.05, count)
    amplitude[0] = 0
    axes = rng.normal(size=(count, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    time = np.arange(frames)[:, None] * 2 * np.pi / frames
    turn = (amplitude * np.sin(phase + speed * time))[..., None] * axes
    return Rotation.from_rotvec(turn.reshape(-1, 3)).as_matrix().reshape(frames, count, 3, 3)


def pose(v, j, p, w, rotations):
    """Global rotations, propagated offsets and a dense blend with row normalization."""
    global_rot = rotations.astype(np.float64, copy=True)
    for i, parent in enumerate(p):
        if i == 0 and parent == -1:
            continue
        if not 0 <= parent < i:
            raise ValueError("Rig must be ordered and have exactly one root")
        global_rot[:, i] = global_rot[:, parent] @ global_rot[:, i]
    offset = bind_translations(j, p, global_rot, np.broadcast_to(j[0], (len(rotations), 3)))
    skin = np.concatenate([global_rot, offset[..., None]], axis=-1).reshape(len(rotations), len(j), 12)
    if w.min() < 0 or not np.allclose(w.sum(1), 1., atol=1e-5):
        raise ValueError("Expected a finite normalized skin")
    unit = w.astype(float)
    blend = (unit / unit.sum(1, keepdims=True) @ skin).reshape(len(rotations), len(v), 3, 4)
    return np.einsum("fvij,vj->fvi", blend, np.column_stack([v, np.ones(len(v))]))


def edges_and_mass(v, f):
    """Each triangle contributes a third of its rest area to each incident edge."""
    a, b, c = v[f].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    ids = np.sort(f[:, [[0, 1], [0, 2], [1, 2]]].reshape(-1, 2), axis=1)
    key, inverse = np.unique(ids[:, 0] * np.int64(len(v)) + ids[:, 1], return_inverse=True)
    u, w = key // len(v), key % len(v)
    weight = np.bincount(inverse.reshape(-1), area.repeat(3))
    length = np.linalg.norm(v[u] - v[w], axis=1)
    keep = length > 1e-7 * np.linalg.norm(np.ptp(v, axis=0))
    if not weight[keep].sum() > 0:
        raise ValueError("Expected a nonzero surface")
    return u[keep], w[keep], length[keep], weight[keep] / weight[keep].sum()


def evaluate_sweep(uid, data, weights, *, methods=("pis", "constant", "angular")):
    vertices, joints = data["vertices"].astype(float), data["joints"].astype(float)
    rotations = sweep(uid, len(joints))
    u, w, length, mass = edges_and_mass(vertices, data["faces"])
    scale = np.linalg.norm(np.ptp(vertices, axis=0))
    _, first, ids = np.unique(vertices, return_index=True, return_inverse=True, axis=0)
    src = first[ids.reshape(-1)]
    repeated = np.flatnonzero(src != np.arange(len(src)))
    result = {"repeated_vertices": len(repeated), "methods": {}}
    for name in ("artist", *methods):
        y = pose(vertices, joints, data["parents"], weights[name], rotations)
        strain = np.abs(np.linalg.norm(y[:, u] - y[:, w], axis=2) / length - 1)
        if name == "artist":
            base = y
            denominator = max(np.linalg.norm(base - vertices), scale * 1e-10)
        seam = y[:, repeated] - y[:, src[repeated]]
        result["methods"][name] = {
            "area_weighted_strain": float(np.mean(strain @ mass)),
            "mean_strain": float(strain.mean()),
            "p95_strain": float(np.quantile(strain, .95, axis=1).mean()),
            "motion_ratio_rms": float(np.linalg.norm(y - vertices) / denominator),
            "trajectory_nrmte": float(np.linalg.norm(y - base) / denominator),
            "max_coincident_separation": float(np.linalg.norm(seam, axis=2).max(initial=0) / scale),
        }
    return result
