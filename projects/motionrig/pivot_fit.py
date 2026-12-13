"""Shared rest pivots from sparse motion with per-frame pose uncertainty."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .capture_fit import _rotation_vectors, _skew, fit_capture, rotation_basis, subtree_weights
from .capture_graph import graph_skin


def center_projection(values, weight):
    """Project the Jacobian or residual off each observed axis's constant mode."""
    frames, samples = weight.shape[:2]
    x = values.reshape(frames, samples, 3, -1)
    w = weight / np.maximum(1.e-12, weight.sum(1, keepdims=True))
    mean = (x * w[..., None]).sum(1, keepdims=True)
    return ((x - mean) * np.sqrt(weight)[..., None]).reshape(frames, 3 * samples, -1)


def _frame_system(rotation, residual, contribution, subtree, children, parents, damping, confidence=None):
    """Eliminate all translations and rotations. Return only the pivot normal equations.

    A and B are the pivot and rotation Jacobians of the same skinned marker.
    Eliminating translation is weighted centering. The Schur complement
    A' A - A' B (B' B + prior)^-1 B' A then measures each pivot only along
    directions that cannot be explained equally well by rotating a joint.
    """
    frames, samples = residual.shape[:2]
    count = len(parents)
    delta = rotation[:, parents[children]] - rotation[:, children]
    design = subtree[None, :, children, None, None] * delta[:, None]
    if confidence is None:
        weight = 1. / np.sqrt(1 + (np.linalg.norm(residual, axis=2) / .007) ** 2)
        normalized = weight / weight.sum(1, keepdims=True)

        def center(value):
            shape = (*weight.shape,) + (1,) * (value.ndim - 2)
            mean = np.sum(value * normalized.reshape(shape), axis=1, keepdims=True)
            return (value - mean) * np.sqrt(weight).reshape(shape)

        target = center(residual).reshape(frames, -1, 1)
        b = -_skew(center(contribution)).transpose(0, 1, 3, 2, 4).reshape(frames, 3 * samples, 3 * count)
        a = center(design).transpose(0, 1, 3, 2, 4).reshape(frames, 3 * samples, -1)
    else:
        weight = confidence / np.sqrt(1 + (residual / .007) ** 2)
        target = center_projection(residual, weight)
        # Missing channels differ by camera, so rotation and centering no longer commute.
        b = -center_projection(_skew(contribution).transpose(0, 1, 3, 2, 4), weight)
        a = center_projection(design.transpose(0, 1, 3, 2, 4), weight)

    links = np.eye(count)[children] - np.eye(count)[parents[children]]
    bt, at = b.transpose(0, 2, 1), a.transpose(0, 2, 1)
    normal = bt @ b + np.kron(links.T @ links, np.eye(3)) * damping
    normal += np.eye(count * 3)[None] * (.000012 * samples / 128)
    relative = rotation[:, children] @ rotation[:, parents[children]].swapaxes(-1, -2)
    rhs = bt @ target - damping * (links.T @ _rotation_vectors(relative)).reshape(frames, -1, 1)
    cross = bt @ a
    solved = np.linalg.solve(normal, np.concatenate([cross, rhs], axis=-1))
    transposed = cross.transpose(0, 2, 1)
    return (
        (at @ a - transposed @ solved[:, :, :-1]).sum(0),
        (at @ target - transposed @ solved[:, :, -1:]).sum(0)[:, 0],
    )


def marginal_step(vertices, parents, pose, markers, tracks, anchor, *, stiffness=.028, confidence=None):
    """Take a bounded pivot step, leaving the translation-equivalent root alone."""
    if stiffness <= 0 or tracks.shape != (len(pose.rotations), len(markers), 3) or not len(tracks):
        raise ValueError("Expected observations aligned to the fitted pose and positive stiffness")
    scale = np.ptp(vertices, axis=0).max()
    if not scale > 0 or not np.isfinite(tracks).all():
        raise ValueError("Nonfinite tracks or zero extent")
    children = np.flatnonzero(parents >= 0)
    if not len(children):
        return pose
    probe = replace(pose, indices=pose.indices[markers], weights=pose.weights[markers])
    basis = rotation_basis(vertices[markers], probe, parents) / scale
    _, subtree = subtree_weights(probe.indices, probe.weights, parents)
    damping = .000075 * len(markers) / 128 * (np.ptp(vertices[:, 2]) / scale) ** 2
    if confidence is not None:
        if confidence.shape != tracks.shape or not np.isfinite(confidence).all() or confidence.min() < 0:
            raise ValueError("Expected nonnegative confidence per coordinate")
        damping = .000075 * len(markers) / 128 * .75
    # Accumulate in blocks to bound memory when the observed motion is long.
    size = min(24, max(1, 500000 // (len(parents) * len(markers))))
    normal = np.zeros((len(children) * 3, len(children) * 3))
    rhs = np.zeros(len(children) * 3)
    for i in range(0, len(tracks), size):
        sl = slice(i, i + size)
        rotation = pose.rotations[sl]
        contribution = np.einsum("fjik,mjk->fmji", rotation, basis)
        residual = tracks[sl] / scale - (pose.roots[sl] / scale)[:, None] - contribution.sum(2)
        lhs, target = _frame_system(
            rotation, residual, contribution, subtree, children, parents, damping,
            None if confidence is None else confidence[sl],
        )
        normal += lhs
        rhs += target
    reg = stiffness * len(tracks) * len(markers) / 128
    rhs += reg * (anchor[children] - pose.pivots[children]).ravel() / scale
    step = np.linalg.solve(normal + np.eye(len(normal)) * reg, rhs).reshape(-1, 3) * scale
    delta = pose.pivots[children] + step - anchor[children]
    length = np.linalg.norm(anchor[children] - anchor[parents[children]], axis=1)
    bound = np.clip(length * .5, .008 * scale, .06 * scale)
    delta *= np.minimum(1, bound / np.maximum(1e-12, np.linalg.norm(delta, axis=-1)))[:, None]
    pivots = anchor.astype(float, copy=True)
    pivots[children] += delta
    return replace(pose, pivots=pivots)


def calibrate_motion(vertices, faces, parents, prior, markers, tracks, *, final=False):
    """Alternate robust pivot updates with pose fits and a motion-conditioned skin."""
    def skin(pose):
        return graph_skin(vertices, faces, parents, pose, markers, tracks, ridge=.007, tether=.041, strength=9.)

    def refit(pose):
        return fit_capture(vertices, parents, pose, markers, tracks, steps=6, initial=pose.rotations)

    pose = fit_capture(vertices, parents, prior, markers, tracks)
    for i in range(2 if final else 3):
        pose = refit(marginal_step(
            vertices, parents, pose, markers, tracks, prior.pivots, stiffness=.055 if final else .028,
        ))
        if i == 1 and not final:
            pose = refit(skin(pose))
    return skin(pose)
