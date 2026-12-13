"""Bounded local joint translation from 3D point tracks, with fixed bind matrices."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .capture_fit import fit_capture, rotation_basis, subtree_weights
from .video_fit import Animation


def link_displacement(pose: Animation, parents, offsets):
    """Map parent-space translation channels to vertex deltas through the skin."""
    _, mass = subtree_weights(pose.indices, pose.weights, parents)
    children = np.flatnonzero(parents >= 0)
    if (
        offsets.shape != pose.rotations.shape[:2] + (3,) or not np.isfinite(offsets).all()
        or np.any(offsets[:, parents < 0] != 0)
    ):
        raise ValueError("Expected finite translations for non-root joints only")
    shift = np.einsum("fjik,fjk->fji", pose.rotations[:, parents[children]], offsets[:, children])
    return np.einsum("vj,fji->fvi", mass[:, children], shift, optimize=True)


def elastic_surface(vertices, parents, pose, offsets):
    basis = rotation_basis(vertices, pose, parents)
    points = np.einsum("fjik,vjk->fvi", pose.rotations, basis, optimize=True) + pose.roots[:, None]
    return points + link_displacement(pose, parents, offsets)


def fit_offsets(vertices, parents, pose, markers, tracks, *, axial=.12, slide=0., penalty=.45, sigma=.55):
    """Fit bounded deviations from rest offsets with rotations and skin frozen.

    A displacement on link j translates every descendant by exactly the same
    amount. After centering, the Jacobian factors into scalar subtree masses
    and a rotating local basis. The quadratic prior penalizes short links
    more strongly, and the hard bounds are fractions of the rest length.
    Each input is one continuous clip. The root is refitted analytically.
    """
    height = np.ptp(vertices[:, 2])
    if (
        not 0 < axial < 1 or not 0 <= slide <= axial or not penalty > 0 or not sigma >= 0
        or not height > 0 or len(markers) < 3 or len(markers) != len(np.unique(markers))
        or np.min(markers) < 0 or np.max(markers) >= len(vertices)
        or tracks.shape != (len(pose.rotations), len(markers), 3) or not np.isfinite(tracks).all()
        or not len(tracks)
    ):
        raise ValueError("Expected valid bounds and one synchronized track per marker")
    subset = replace(pose, indices=pose.indices[markers], weights=pose.weights[markers])
    _, cumulative = subtree_weights(subset.indices, subset.weights, parents)
    children = np.flatnonzero(parents >= 0)
    links = pose.pivots[children] - pose.pivots[parents[children]]
    lengths = np.linalg.norm(links, axis=-1)
    axes = links / np.maximum(1e-8, lengths[:, None])
    mass = cumulative[:, children]
    centered = mass - mass.mean(0)
    rotation = pose.rotations[:, parents[children]]
    basis = rotation_basis(vertices[markers], subset, parents)
    error = tracks - np.einsum("fjik,mjk->fmi", pose.rotations, basis, optimize=True)
    residual = error - error.mean(1, keepdims=True)
    # A unit change of a coefficient is a physical shift. For transverse
    # motion we parameterize an ellipsoid using its symmetric square root.
    if slide:
        ratio = slide / axial
        projection = (1 - ratio) * axes[:, :, None] * axes[:, None, :] + ratio * np.eye(3)
    else:
        projection = axes[:, :, None]
    world = rotation @ projection
    frames, joints, _, dim = world.shape
    gram = np.einsum("fjik,flin->fjkln", world, world)
    normal = (gram * (centered.T @ centered)[None, :, None, :, None]).reshape(frames, joints * dim, joints * dim)
    ids = np.arange(joints * dim)
    weight = penalty * (len(markers) / 64) * (1 + (.05 * height / np.maximum(lengths, .005 * height)) ** 2)
    normal[:, ids, ids] += np.repeat(weight, dim)
    rhs = np.einsum("fjik,fji->fjk", world, centered.T @ residual)
    delta = np.linalg.solve(normal, rhs.reshape(frames, -1, 1)).reshape(frames, joints, dim)
    if sigma:
        delta = gaussian_filter1d(delta, sigma=sigma, axis=0, mode="nearest")
    bound = axial * np.minimum(lengths, .25 * height)
    delta *= np.minimum(1., bound / np.maximum(1e-10, np.linalg.norm(delta, axis=-1)))[..., None]
    offsets = np.zeros(pose.rotations.shape[:2] + (3,))
    offsets[:, children] = np.einsum("jik,fjk->fji", projection, delta)
    correction = np.einsum("fjik,fjk->fji", world, delta)
    roots = error.mean(1) - mass.mean(0) @ correction
    return replace(pose, roots=roots), offsets


def fit_elastic(vertices, parents, pose, markers, tracks, *, axial=.25, slide=.25, penalty=.8, sigma=.5, rounds=3):
    """Alternate relative rotations and parent-space translations on one frozen rig.

    Setting axial to zero gives the rotation-only control with the same step
    schedule. A nonzero axial value and zero slide allow changes in length only.
    """
    if rounds < 0 or axial < 0 or (axial == 0 and slide != 0):
        raise ValueError("Expected a valid displacement budget and nonnegative rounds")
    out = pose
    offsets = np.zeros(out.rotations.shape[:2] + (3,))
    for i in range(rounds + 1):
        if i:
            probe = replace(out, indices=out.indices[markers], weights=out.weights[markers])
            residual = tracks - link_displacement(probe, parents, offsets)
            out = fit_capture(vertices, parents, out, markers, residual, steps=4, initial=out.rotations)
        if axial:
            out, offsets = fit_offsets(
                vertices, parents, out, markers, tracks, axial=axial, slide=slide, penalty=penalty, sigma=sigma,
            )
    return out, offsets
