"""Offline inference pass for MotionRig animation, contact and flight timing.

All public geometry uses the same Z-up box and scale as the GLB exporter.
Schedules specify seconds, metres of clearance and dimensionless tolerances.
This module and its MuJoCo dependency are optional during training and scoring.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation, Slerp

from .centroidal import CentroidalModel, inertials
from .contact_fit import Schedule, Sole, conserve_spin, densify, fit_motion, reconcile
from .schema import REST_HEIGHT
from .video_fit import Animation


@dataclass(frozen=True)
class PhysicalMotion:
    animation: Animation
    offsets: np.ndarray
    times_s: np.ndarray
    source_keys: np.ndarray
    centroid_m: np.ndarray


def _surface_floor(vertices, pivots, parents, indices, weights):
    """Cache sparse LBS coefficients. Calculate only the vertical coordinate."""
    point = np.column_stack((vertices, np.ones(len(vertices))))
    values = (weights[:, :, None] * point[:, None]).reshape(-1)
    columns = (indices.astype(np.int64)[:, :, None] * 4 + np.arange(4)).ravel()
    rows = np.arange(0, len(values) + 1, 4 * weights.shape[1])
    basis = csr_matrix((values, columns, rows), shape=(len(vertices), 4 * len(pivots)))
    basis.eliminate_zeros()

    def height(rotations, roots, offsets):
        z = rotations[:, :, 2]
        world = np.empty(z.shape[:2])
        world[:, 0] = roots[:, 2]
        for j, p in enumerate(parents[1:], 1):
            world[:, j] = world[:, p] + np.sum(z[:, p] * (pivots[j] - pivots[p] + offsets[:, j]), axis=1)
        shift = world - np.einsum("tjk,jk->tj", z, pivots)
        data = np.concatenate([z, shift[..., None]], axis=2).reshape(len(z), -1)
        return np.concatenate([(basis @ data[i:i + 64].T).min(0) for i in range(0, len(z), 64)])

    return height


def refine_schedule(schedule: Schedule, times, subdivisions):
    """Densify the contact mask without creating unsupported transfer frames."""
    key = np.arange(len(times))
    lo, hi = key // subdivisions, (key + subdivisions - 1) // subdivisions
    flights = tuple((i * subdivisions, j * subdivisions) for i, j in schedule.flights)
    use = schedule.stance[lo] & schedule.stance[hi]
    air = np.zeros(len(times), bool)
    for i, j in flights:
        air[i + 1:j] = True
    transfer = ~air & ~use.any(axis=1)
    use[transfer] = schedule.stance[lo[transfer]]
    lift = np.column_stack([np.interp(times, schedule.times, row) for row in schedule.clearance.T])
    for k, mask in enumerate(use.T):
        if mask.any():
            # Let swing feet lift off between successive planted patches.
            contact = times[mask]
            j = np.searchsorted(contact, times)
            distance = np.minimum(abs(times - contact[j - 1]), abs(times - contact[j.clip(max=len(contact) - 1)]))
            lift[:, k] = np.maximum(lift[:, k], np.minimum(.013 * schedule.scale, .38 * distance))
            lift[mask, k] = 0.
    return replace(schedule, times=times, stance=use, clearance=lift, flights=flights)


def _guard(rotations, roots, offsets, times, parents, floor, subdivisions):
    """Probe the interpolation used by glTF and add synchronized low keys."""
    pos = np.arange((len(times) - 1) * subdivisions + 1)
    original = pos % subdivisions == 0
    at = np.interp(pos / subdivisions, np.arange(len(times)), times)
    local = rotations.copy()
    local[:, 1:] = rotations[:, parents[1:]].swapaxes(-1, -2) @ rotations[:, 1:]
    pose = np.stack([Slerp(times, Rotation.from_matrix(r))(at).as_matrix() for r in local.swapaxes(0, 1)], axis=1)
    for j, p in enumerate(parents[1:], 1):
        pose[:, j] = pose[:, p] @ pose[:, j]
    left = (pos // subdivisions).clip(max=len(times) - 2)
    alpha = (pos / subdivisions - left)[:, None]
    root = roots[left] * (1. - alpha) + roots[left + 1] * alpha
    shift = offsets[left] * (1. - alpha[:, :, None]) + offsets[left + 1] * alpha[:, :, None]
    low = floor(pose, root, shift)
    insert = (low < -1.2e-5) & ~original
    root[insert, 2] += 3.e-6 - low[insert]
    pose[original] = rotations
    keep = original | insert
    return pose[keep], root[keep], shift[keep], at[keep], np.flatnonzero(original[keep])


def _validate(animation, parents, groups, schedule, offsets, height, steps, dense_steps, guard):
    n, j = len(schedule.times), len(parents)
    if (
        n < 4 or schedule.times[0] != 0 or np.any(np.diff(schedule.times) <= 0)
        or height <= 0 or not np.isfinite(height) or steps < 1 or dense_steps < 0
        or not isinstance(guard, int) or guard < 1
    ):
        raise ValueError("Need a positive height, solve budget and increasing clock from zero with at least four keys")
    if (
        not j or groups.shape != (j,) or not np.issubdtype(groups.dtype, np.integer)
        or not np.array_equal(np.unique(groups), np.arange(len(np.unique(groups))))
        or animation.pivots.shape != (j, 3) or animation.roots.shape != (n, 3)
        or offsets.shape != (n, j, 3) or np.any(offsets[:, 0])
        or animation.rotations.shape != (n, j, 3, 3)
    ):
        raise ValueError("Expected contiguous rotation groups and matching roots, offsets and rotations")
    if (
        schedule.stance.ndim != 2 or len(schedule.stance) != n or schedule.stance.dtype != bool
        or schedule.stance.shape != schedule.clearance.shape or np.any(schedule.clearance < 0)
        or np.any(schedule.clearance[schedule.stance] != 0) or schedule.rotation_scale.shape != (max(groups) + 1, 3)
        or np.any(schedule.rotation_scale <= 0) or schedule.scale <= 0 or schedule.friction < 0
    ):
        raise ValueError("Incorrect stance, clearance or rotation scales")
    for x in (schedule.times, schedule.clearance, schedule.rotation_scale, schedule.scale, schedule.friction,
              animation.rotations, animation.roots, animation.pivots, offsets):
        if not np.isfinite(x).all():
            raise ValueError("Invalid animation or schedule")
    schedule.airborne()
    r = animation.rotations
    if not np.allclose(r.swapaxes(-2, -1) @ r, np.eye(3), atol=1e-5) or (np.linalg.det(r) <= 0).any():
        raise ValueError("Expected proper world rotations")


def project_motion(
    vertices, faces, parents, animation, groups, support_ids, schedule, *, height_m=1.7,
    offsets=None, resolution=110, subdivisions=4, steps=14, dense_steps=0, guard=3,
    target_centroid_m=None, project_spin=True,
):
    """Fit on the specified clock and bake a continuous skinned motion.

    Feed the resulting animation, offsets and times_s to export_prediction_to_glb.
    The optional dense pass keeps the same joint groups, with a tighter pose
    prior and stronger contacts. Supply explicit swing clearance for hands or
    other parts that need to stay off the floor. No joint labels are assumed.
    """
    parents, groups = np.asarray(parents), np.asarray(groups)
    if offsets is None:
        offsets = np.zeros(animation.rotations.shape[:2] + (3,))
    _validate(animation, parents, groups, schedule, offsets, height_m, steps, dense_steps, guard)
    if schedule.slip_speed is not None and (schedule.slip_speed <= 0 or not np.isfinite(schedule.slip_speed)):
        raise ValueError("Expected positive slip speed")
    scale = height_m / REST_HEIGHT
    vertices = np.asarray(vertices, dtype=float) * scale
    pivots = np.asarray(animation.pivots, dtype=float) * scale
    skin = animation.indices, animation.weights
    if len(support_ids) != schedule.stance.shape[1] or len(support_ids) == 0:
        raise ValueError("Expected one list of support vertices per contact column")
    for ids in support_ids:
        idx = np.asarray(ids)
        if (
            idx.ndim != 1 or not len(idx) or not np.issubdtype(idx.dtype, np.integer)
            or idx.min() < 0 or idx.max() >= len(vertices)
        ):
            raise ValueError("Invalid vertex in support patch")
    body = inertials(vertices, faces, pivots, *skin, resolution=resolution)
    model = CentroidalModel(pivots, parents, body)
    floor = _surface_floor(vertices, pivots, parents, *skin)
    soles = [Sole.from_skin(vertices, pivots, *skin, ids) for ids in support_ids]
    rotations = np.asarray(animation.rotations, dtype=float)
    roots, shifts, times = animation.roots * scale, offsets * scale, schedule.times
    if target_centroid_m is None:
        target, _ = model.sample(model.coordinates(rotations, roots, shifts))
        # Avoid fitting the old unphysical arc in the interior of a flight.
        for i, j in schedule.flights:
            target[i:j + 1] = model.ballistic(times[i:j + 1], target[i], target[j])
    else:
        target = np.asarray(target_centroid_m, dtype=float)
        if target.shape != roots.shape or not np.isfinite(target).all():
            raise ValueError("Expected one centroid target in metres per key")
    pose, root = fit_motion(
        model, pivots, rotations, roots, shifts, groups, soles, schedule, steps=steps, target=target,
    )
    pose, root, shifts, times = densify(pose, root, shifts, times, parents, subdivisions)
    cfg = refine_schedule(schedule, times, subdivisions)
    if dense_steps:
        cfg = replace(cfg, rotation_scale=.42 * cfg.rotation_scale)
        pose, root = fit_motion(
            model, pivots, pose, root, shifts, groups, soles, cfg, steps=dense_steps, contact_weight=6.,
        )
    if project_spin and cfg.flights:
        pose, root = conserve_spin(model, pose, root, shifts, times, cfg.flights)
    root = reconcile(model, pose, root, shifts, times, cfg.flights, floor)
    pose, root, shifts, times, ix = _guard(pose, root, shifts, times, parents, floor, guard)
    centroid, _ = model.sample(model.coordinates(pose, root, shifts))
    result = replace(animation, rotations=pose, roots=root / scale)
    return PhysicalMotion(result, shifts / scale, times, ix[::subdivisions], centroid)
