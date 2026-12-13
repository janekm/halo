"""Synthetic surface observations for a motion-assisted RigNet experiment.

The reference rig generates two disjoint sets of probes. The fitting interface
provides sparse 3D correspondences. There is no image tracking in this test.
"""

from __future__ import annotations

import hashlib

import numpy as np
from scipy.spatial.transform import Rotation

from .capture_fit import surface_markers
from .motion_skinning import bind_translations
from .rignet_mesh import canonical
from .schema import REST_HEIGHT
from .verifier import chamfer_b2b, chamfer_j2j


def reference(raw):
    v, linear, offset = canonical(raw["vertices"])
    weights = np.maximum(0, raw["skin"].astype(float))
    return {
        "vertices": v, "faces": raw["faces"], "joints": raw["joints"] * linear + offset,
        "parents": raw["parents"], "weights": weights / weights.sum(1, keepdims=True),
    }


def sample(uid, model, stage, *, fraction=1.):
    """Excite the joints, preserving the artist's complete input skin, even beyond four weights."""
    x, j, p, w = (model[key] for key in ("vertices", "joints", "parents", "weights"))
    seed = int.from_bytes(hashlib.sha256(f"motion/split/{stage}/{uid}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    if stage == "calibration":
        count = 24
        axes = rng.normal(size=(count, len(j), 3))
        vectors = axes / np.linalg.norm(axes, axis=2, keepdims=True) * rng.uniform(-.55, .55, (*axes.shape[:2], 1))
        translation = rng.normal(0, .06, size=(count, 3))
    elif stage in ("slow", "fast"):
        count = 12
        # Two independent continuous sweeps, on unseen axes. The second has
        # larger angles and higher frequency than the calibration distribution.
        phase = np.linspace(0, 1, count)
        axes = rng.normal(size=(len(j), 3))
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        freq = (.76 if stage == "slow" else 1.75) * rng.uniform(.7, 1.3, len(j))
        angle = 2 * np.pi * phase[:, None] * freq + rng.uniform(-np.pi, np.pi, len(j))
        extent = (.32 if stage == "slow" else .72) * rng.uniform(.35, 1., len(j))
        vectors = axes * (extent * np.sin(angle))[..., None]
        translation = np.stack([phase * .2, .35 * phase, .07 * np.sin(phase * np.pi)], -1)
    else:
        raise ValueError("Unknown capture split")
    if fraction != 1.:
        if not 0. <= fraction < 1. or stage != "calibration":
            raise ValueError("Intermediate poses only apply to calibration motions")
        vectors *= fraction
        translation *= fraction
    rot = Rotation.from_rotvec(vectors.reshape(-1, 3)).as_matrix().reshape(count, len(j), 3, 3)
    for k in range(1, len(j)):
        rot[:, k] = rot[:, p[k]] @ rot[:, k]
    shift = bind_translations(j, p, rot, j[0] + translation * REST_HEIGHT)
    xf = np.concatenate([rot, shift[..., None]], axis=-1).reshape(count, len(j), 12)
    transforms = (w @ xf).reshape(count, len(x), 3, 4)
    return np.einsum("fvij,vj->fvi", transforms, np.column_stack([x, np.ones(len(x))]))


def markers(vertices):
    """Allocate disjoint tracks by rest geometry. Reserve at least half the unique positions."""
    count = len(np.unique(vertices, axis=0))
    fit = min(192, count // 3)
    query = min(64, count // 6)
    order = surface_markers(vertices, fit + query)
    # Spread the sparser test markers over the whole surface.
    return order[query:], order[:query]


def observe(target, indices):
    """One spatial quantum is one part in 1024 of the largest side."""
    quantum = REST_HEIGHT / 1024.
    return np.rint(target[:, indices] / quantum) * quantum


def geometry(joints, parents, reference_joints, reference_parents):
    def segments(p):
        return [(int(j), i) for i, j in enumerate(p) if j >= 0]

    return {
        "joints": len(parents), "j2j": chamfer_j2j(joints, reference_joints),
        "b2b": chamfer_b2b(joints, segments(parents), reference_joints, segments(reference_parents)),
    }


def evaluation_mass(v, f, train, query):
    """Area weighting for surface points unobserved in either set of tracks."""
    _, remap = np.unique(v, axis=0, return_inverse=True)
    remap = remap.reshape(-1)
    hidden = ~np.isin(remap, remap[np.r_[train, query]])
    x, y, z = v[f].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(y - x, z - x), axis=1)
    mass = np.bincount(f.ravel(), weights=area.repeat(3), minlength=len(v)) * hidden
    if mass.sum() <= 0:
        raise ValueError("No unobserved surface area")
    return mass / mass.sum()
