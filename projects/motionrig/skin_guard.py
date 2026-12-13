"""Repair implausible distant influences and bound the effect of strain reduction."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .motion_skinning import bind_translations
from .video_fit import Animation, condition_skin


def distances(vertices, pose, parents):
    """Distance to the nearest outgoing segment of each active joint, or its pivot."""
    points = vertices[:, None, :]
    start = pose.pivots[pose.indices]
    delta = points - start
    length = np.linalg.norm(delta, axis=-1)
    for j, p in enumerate(parents):
        if p < 0:
            continue
        rows, cols = np.where(pose.indices == p)
        direction = pose.pivots[j] - pose.pivots[p]
        u = delta[rows, cols]
        coeff = np.clip(u @ direction / max(1e-10, direction @ direction), 0, 1)
        residual = np.linalg.norm(u - coeff[:, None] * direction, axis=-1)
        length[rows, cols] = np.minimum(length[rows, cols], residual)
    return length


def _tracks(vertices, parents, pose):
    shift = bind_translations(pose.pivots, parents, pose.rotations, pose.roots)
    for r, t in zip(pose.rotations, shift, strict=True):
        yield np.einsum("vkij,vj->vki", r[pose.indices], vertices) + t[pose.indices]


def repair_influences(vertices, parents, pose: Animation, *, use_motion=True) -> Animation:
    """Downweight influences remote from the surface that pull away during use.

    The closest *supported* driver is retained. A distant driver that follows
    the local one adds no motion error and survives the motion-aware check.
    """
    height = float(np.ptp(vertices[:, 2]))
    if height <= 0 or not len(pose.rotations):
        raise ValueError("Expected a nonempty mesh and at least one frame")
    d = distances(vertices, pose, parents) / height
    nearest = np.where(pose.weights > 1e-6, d, np.inf).argmin(1)
    near = d[np.arange(len(vertices)), nearest]
    remote = np.clip((d - 2.5 * near[:, None] - 0.045) / 0.055, 0, 1)
    if use_motion:
        mismatch = np.zeros_like(remote)
        for points in _tracks(vertices, parents, pose):
            offset = points - points[np.arange(len(points)), nearest, None]
            mismatch = np.maximum(mismatch, np.linalg.norm(offset, axis=-1))
        remote *= np.clip((mismatch / height - 0.035) / 0.085, 0, 1)
    weights = pose.weights * (1 - remote)
    return replace(pose, weights=weights / weights.sum(1, keepdims=True))


def constrained_skin(vertices, faces, parents, pose, *, device, steps=60, radius=0.003):
    """Limit each vertex's departure from its input track at every calibration pose.

    The correction interpolates two four-weight skins on the same support, so
    linear blend skinning makes the displacement constraint exact at these poses.
    The bound is relative to the rest height and does not cover unseen poses.
    """
    if not 0 < radius < 1 or not len(pose.rotations):
        raise ValueError("Expected positive relative radius and calibration motion")
    solution = condition_skin(vertices, faces, parents, pose, device=device, steps=steps)
    if not np.array_equal(solution.indices, pose.indices):
        raise ValueError("Expected shared influences at coincident seam positions")
    update = solution.weights - pose.weights
    amplitude = np.zeros(len(vertices))
    for points in _tracks(vertices, parents, pose):
        delta = np.einsum("vki,vk->vi", points - points[:, :1], update)
        amplitude = np.maximum(amplitude, np.linalg.norm(delta, axis=-1))
    fraction = np.minimum(1.0, radius * np.ptp(vertices[:, 2]) / np.maximum(1e-10, amplitude))
    weights = pose.weights + fraction[:, None] * update
    return replace(pose, weights=weights / weights.sum(1, keepdims=True))
