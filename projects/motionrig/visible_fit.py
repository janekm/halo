"""Joint calibration from partial front and side observations in two orthographic cameras."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .capture_fit import _rotation_vectors, _rotations, _skew, rotation_basis, subtree_weights
from .capture_graph import graph_skin
from .eval_video_fit import _surface
from .motion_branches import collapse
from .pivot_fit import center_projection, marginal_step


def _measure(points, target, confidence, width):
    residual = target - points.sum(2)
    shift = (residual * confidence).sum(1) / np.maximum(confidence.sum(1), .01)
    for _ in range(2):
        weights = confidence / np.sqrt(1 + ((residual - shift[:, None]) / width) ** 2)
        norm = weights / np.maximum(1e-12, weights.sum(1, keepdims=True))
        shift = (norm * residual).sum(1)
    return residual - shift[:, None], weights, norm


def fit_visible(vertices, parents, skin, markers, tracks, confidence, *, start=None, steps=14):
    """Fit rotations and translation to a variable set of observed world coordinates.

    Root displacement along a fully hidden axis is unknown. Keep its initial
    rest coordinate, so a front-only calibration has no side-channel signal.
    """
    frames, n = tracks.shape[:2]
    joints = len(parents)
    scale = np.ptp(vertices, axis=0).max()
    if (
        n != len(markers) or not frames or not n or not scale > 0 or steps < 1
        or tracks.shape != (frames, n, 3) or confidence.shape != tracks.shape
        or not np.isfinite(tracks).all() or not np.isfinite(confidence).all()
        or confidence.min() < 0 or confidence.max() > 1
        or (start is not None and start.shape != (frames, joints, 3, 3))
    ):
        raise ValueError("Expected finite observations with per-axis confidence in [0,1]")
    sensor = replace(skin, indices=skin.indices[markers], weights=skin.weights[markers])
    basis = rotation_basis(vertices[markers], sensor, parents) / scale
    children = np.flatnonzero(parents >= 0)
    links = np.eye(joints)[children] - np.eye(joints)[parents[children]]
    penalty = np.kron(links.T @ links, np.eye(3))
    bend = .000075 * n / 128 * .75
    block = max(1, 500000 // (n * joints))
    rotations = np.tile(np.eye(3), (frames, joints, 1, 1)) if start is None else start.copy()
    roots = np.empty((frames, 3))
    root = skin.pivots[np.flatnonzero(parents < 0)[0]]
    for offset in range(0, frames, block):
        sl = slice(offset, offset + block)
        r, target, quality = rotations[sl], tracks[sl] / scale, confidence[sl]
        for i in range(steps):
            points = np.einsum("fjik,mjk->fmji", r, basis)
            width = max(.011, .1 * .57**i) if start is None else .012
            d, weight, norm = _measure(points, target, quality, width)
            error = (d * np.sqrt(weight)).reshape(len(r), -1, 1)
            jac = -center_projection(_skew(points).transpose(0, 1, 3, 2, 4), weight)
            bt = jac.transpose(0, 2, 1)
            rhs = bt @ error
            if len(children):
                relative = r[:, children] @ r[:, parents[children]].swapaxes(-1, -2)
                rhs -= bend * (links.T @ _rotation_vectors(relative)).reshape(len(r), -1, 1)
            damping = n / 128 * (.0009 * .54**i + .000012)
            normal = bt @ jac + bend * penalty + np.eye(3 * joints)[None] * damping
            step = np.linalg.solve(normal, rhs).reshape(len(r), joints, 3)
            step /= np.maximum(1, np.linalg.norm(step, axis=-1, keepdims=True) / .48)
            r[:] = _rotations(step) @ r
        residual = target - np.einsum("fjik,mjk->fmji", r, basis).sum(2)
        roots[sl] = np.where(quality.sum(1) > 0, (norm * residual).sum(1) * scale, root)
    return replace(skin, rotations=rotations, roots=roots)


def calibrate_visible(vertices, faces, parents, prior, markers, tracks, confidence, *, stiffness=.018):
    """Use the current prediction as a neutral constraint on unobserved coordinates."""
    scale = np.ptp(vertices, axis=0).max()

    def attach(pose):
        sensor = replace(pose, indices=pose.indices[markers], weights=pose.weights[markers])
        prediction = _surface(vertices[markers], parents, sensor)
        error = tracks - prediction
        coeff = confidence / np.sqrt(1 + (error / (.027 * scale)) ** 2)
        return graph_skin(
            vertices, faces, parents, pose, markers, prediction + coeff * error,
            ridge=.007, tether=.041, strength=9.,
        )

    def refit(pose):
        return fit_visible(vertices, parents, pose, markers, tracks, confidence, start=pose.rotations, steps=6)

    pose = fit_visible(vertices, parents, prior, markers, tracks, confidence)
    for i in range(3):
        pose = refit(marginal_step(
            vertices, parents, pose, markers, tracks, prior.pivots, stiffness=stiffness, confidence=confidence,
        ))
        if i == 1:
            pose = refit(attach(pose))
    return attach(pose)


def reconstruct_visible(vertices, faces, parents, prior, markers, tracks, confidence):
    """Prune only when the mean visibility supports the motion estimates on both sides."""
    fixed = calibrate_visible(vertices, faces, parents, prior, markers, tracks, confidence)
    children = np.flatnonzero(parents >= 0)
    if not len(children):
        return parents, fixed
    r = fit_visible(vertices, parents, fixed, markers, tracks, confidence).rotations
    relative = r @ r[:, parents].swapaxes(-1, -2)
    rms = np.sqrt(np.mean(np.linalg.norm(_rotation_vectors(relative), axis=2)**2, axis=0))
    _, subtree = subtree_weights(fixed.indices[markers], fixed.weights[markers], parents)
    observed = confidence.mean((0, 2))
    support = np.minimum(observed @ subtree, observed @ (1. - subtree))
    keep = (rms >= np.median(rms[children]) * .57) | (parents < 0) | (support < 1.5)
    tree, initial = collapse(parents, prior, keep)
    reduced = calibrate_visible(vertices, faces, tree, initial, markers, tracks, confidence)
    return tree, calibrate_visible(vertices, faces, tree, reduced, markers, tracks, confidence, stiffness=.04)
