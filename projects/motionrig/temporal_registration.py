"""Select and refine a path of articulated poses from two ordinary matte views."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from .eval_video_fit import _surface
from .matte_tracks import align, render
from .visible_fit import fit_visible


def image_loss(observed, predicted):
    """Normalize by foreground area so the sky cannot win the comparison."""
    if predicted.shape != observed.shape or observed.ndim != 4 or observed.shape[0] != 2:
        raise ValueError("Expected matching front and side films")
    mask = observed > 51
    support = mask | (predicted > 51)
    difference = np.abs(observed.astype("f") - predicted)
    shade = (difference * support).sum(axis=(-2, -1)) / 200.
    contour = (mask ^ (predicted > 51)).sum(axis=(-2, -1))
    return ((shade + .4 * contour) / np.maximum(1, support.sum(axis=(-2, -1)))).mean(axis=0)


def coherent_path(loss, points, *, limit=None):
    """Dynamic programming over pairs of adjacent poses with an acceleration cost."""
    frames, states = loss.shape
    if frames < 2 or points.shape[:2] != loss.shape or not np.isfinite(loss).all() or not np.isfinite(points).all():
        raise ValueError("Expected a finite surface for each candidate at two or more times")

    def distance(delta):
        return np.linalg.norm(delta, axis=-1).mean(axis=-1)

    cost = loss[0, :, None] + loss[1, None, :] + .09 * distance(points[1, None, :] - points[0, :, None])
    back = []
    for i in range(2, frames):
        prev = points[i - 2, :, None, None]
        current = points[i - 1, None, :, None]
        after = points[i, None, None, :]
        penalty = .87 * distance(prev - 2. * current + after)
        if limit is not None:
            penalty = limit * np.tanh(penalty / limit)
        proposal = cost[..., None] + penalty
        back.append(proposal.argmin(0))
        cost = proposal.min(0) + loss[i][None, :]
    path = np.empty(frames, np.int64)
    path[-2:] = np.unravel_index(cost.argmin(), (states, states))
    for i in range(frames - 3, -1, -1):
        path[i] = back[i][path[i + 1], path[i + 2]]
    return path


def trajectory_target(signal, confidence, extent):
    """Robust acceleration regularizer. Constant-velocity motion is in its null space."""
    frames = len(signal)
    if frames < 3 or confidence.shape != signal.shape or extent <= 0.:
        raise ValueError("Expected at least three time samples")
    difference = np.diff(np.eye(frames), n=2, axis=0)
    flat = signal.reshape(frames, -1)
    accel = (difference @ flat).reshape(frames - 2, -1, 3)
    weight = 1. / np.sqrt(1. + (np.linalg.norm(accel, axis=-1) / (.085 * extent)) ** 2)
    # Each trajectory has three independent axes. The data precision grows
    # with optical support. The floor anchors fully hidden runs to the rig.
    q = .17 + confidence.reshape(frames, -1).T
    matrix = (difference.T[None] * weight.T[:, None]) @ difference
    system = .32 * np.repeat(matrix, 3, axis=0)
    t = np.arange(frames)
    system[:, t, t] += q
    result = np.linalg.solve(system, (q * flat.T)[..., None])[:, :, 0].T
    return result.reshape(signal.shape)


def choose_pose(x, faces, m, images, tree, candidates, *, zoom, limit=None):
    extent = np.ptp(x, axis=0).max()
    losses, motions = [], []
    for pose in candidates:
        y = _surface(x, tree, pose)
        losses.append(image_loss(images, render(x, faces, y, size=images.shape[-1], zoom=zoom)))
        motions.append(y[:, m] / extent)
    path = coherent_path(np.stack(losses, 1), np.stack(motions, 1), limit=limit)
    frames = np.arange(len(path))
    return replace(
        candidates[0],
        rotations=np.stack([a.rotations for a in candidates])[path, frames],
        roots=np.stack([a.roots for a in candidates])[path, frames],
    )


def temporal_refit(x, faces, m, images, tree, pose, *, zoom):
    """Re-estimate optical correspondences after each temporally coupled step."""
    extent = np.ptp(x, axis=0).max()
    for window in (13, 11, 9):
        y = _surface(x, tree, pose)
        obs, q = align(x, faces, m, images, y, window=window, zoom=zoom)
        points = y[:, m]
        diff = obs - points
        weight = q / np.sqrt(1. + (diff / (.028 * extent)) ** 2)
        natural = trajectory_target(points + weight * diff, weight, extent)
        mix = weight / (.48 + weight)
        target = natural + mix * (obs - natural)
        pose = fit_visible(
            x, tree, pose, m, target, (.28 + weight).clip(0., 1.), start=pose.rotations, steps=6,
        )
    return pose


def image_guided_pose(x, faces, m, images, tree, chosen, refined, *, zoom):
    """Reconcile temporal regularity with evidence in fast-moving silhouettes.

    Reproject the direct and temporally regularized estimates, then search
    between them on the rotation manifold. Using a bounded loss for acceleration
    allows a rapid excursion when the film supports it.
    """
    shape = chosen.rotations.shape
    delta = refined.rotations @ chosen.rotations.swapaxes(-1, -2)
    tangent = Rotation.from_matrix(delta.reshape(-1, 3, 3)).as_rotvec()
    candidates = [chosen]
    for fraction in (.25, .5, .75):
        rotation = Rotation.from_rotvec(fraction * tangent).as_matrix().reshape(shape)
        candidates.append(replace(
            chosen, rotations=rotation @ chosen.rotations,
            roots=chosen.roots + fraction * (refined.roots - chosen.roots),
        ))
    candidates.append(refined)
    return choose_pose(x, faces, m, images, tree, candidates, zoom=zoom, limit=.05)
