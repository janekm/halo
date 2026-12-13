"""Fit articulated rotations to a sparse set of 3D surface tracks.

In world rotations, forward kinematics followed by linear blend skinning is
linear apart from the rotation constraint. Each downstream vertex inherits
the parent's rotated link once, weighted by its total mass in that subtree.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import topological_order
from .video_fit import Animation


def subtree_weights(indices, weights, parents):
    order, valid = topological_order(parents)
    if not valid:
        raise ValueError("Expected one rooted tree")
    if (
        indices.ndim != 2 or not 0 < indices.shape[1] <= 4 or indices.shape != weights.shape
        or not np.issubdtype(indices.dtype, np.integer) or not len(indices)
        or indices.min() < 0 or indices.max() >= len(parents)
        or weights.min() < 0 or not np.allclose(weights.sum(1), 1, atol=1e-5)
    ):
        raise ValueError("Expected normalized sparse influences")
    dense = np.zeros((len(indices), len(parents)))
    np.add.at(dense, (np.arange(len(dense))[:, None], indices), weights)
    cumulative = dense.copy()
    for j in order[:0:-1]:
        cumulative[:, parents[j]] += cumulative[:, j]
    return dense, cumulative


def rotation_basis(vertices, skin, parents):
    """Return B such that points[m] = root + sum_j R[j] @ B[m,j]."""
    local, subtree = subtree_weights(skin.indices, skin.weights, parents)
    basis = local[..., None] * (vertices[:, None, :] - skin.pivots[None, :, :])
    for j, parent in enumerate(parents):
        if parent >= 0:
            basis[:, parent] += subtree[:, j, None] * (skin.pivots[j] - skin.pivots[parent])
    return basis


def _skew(points):
    x, y, z = np.moveaxis(points, -1, 0)
    zero = np.zeros_like(x)
    return np.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*points.shape, 3)


def _rotation_vectors(matrices):
    return Rotation.from_matrix(matrices.reshape(-1, 3, 3)).as_rotvec().reshape(*matrices.shape[:-2], 3)


def _rotations(vectors):
    return Rotation.from_rotvec(vectors.reshape(-1, 3)).as_matrix().reshape(*vectors.shape, 3)


def _initialize(vertices, target, skin, parents, order):
    """Use neighbouring markers for a proper-rotation fit even on short links."""
    local, _ = subtree_weights(skin.indices, skin.weights, parents)
    weights = local.copy()
    for j in order[1:]:
        weights[:, parents[j]] += 0.55 * local[:, j]
        weights[:, j] += 0.08 * local[:, parents[j]]
    rotations = np.zeros((len(target), len(order), 3, 3))
    for j in order:
        w = weights[:, j]
        parent = np.eye(3) if parents[j] < 0 else rotations[:, parents[j]]
        if parents[j] < 0:
            w = w + 0.015
        elif w.sum() < 0.01:
            rotations[:, j] = parent
            continue
        centered = (vertices - np.average(vertices, weights=w, axis=0)) * w[:, None]
        covariance = target.transpose(0, 2, 1) @ centered + 0.0006 * parent
        u, _, vt = np.linalg.svd(covariance)
        u[:, :, -1] *= np.sign(np.linalg.det(u @ vt))[:, None]
        rotations[:, j] = u @ vt
    return rotations


def fit_capture(vertices, parents, skin: Animation, markers, tracks, *, steps=12, initial=None, bend=0.000075):
    """Optimize poses only. Neither the pivots nor the skin can move in this step.

    Translation is solved analytically by centering. Damped Gauss-Newton steps
    live in the tangent space at each world rotation. A parent-relative prior
    resolves twists on branches with too few observed surface points.
    """
    order, valid = topological_order(parents)
    height = np.ptp(vertices[:, 2])
    if (
        not valid or height <= 0 or not np.isfinite(height) or steps < 1 or bend < 0
        or tracks.shape != (len(tracks), len(markers), 3) or not len(tracks)
        or len(markers) < 3 or not np.isfinite(tracks).all()
        or np.min(markers) < 0 or np.max(markers) >= len(vertices) or len(np.unique(markers)) != len(markers)
    ):
        raise ValueError("Expected a tree and synchronized 3D marker samples")
    probe = replace(skin, indices=skin.indices[markers], weights=skin.weights[markers])
    basis = rotation_basis(vertices[markers], probe, parents) / height
    center = basis.mean(0)
    basis -= center
    target = (tracks - tracks.mean(1, keepdims=True)) / height
    frames, joints = len(tracks), len(order)
    if initial is None:
        rotations = _initialize(vertices[markers] / height, target, probe, parents, order)
    else:
        if initial.shape != (frames, joints, 3, 3) or not np.isfinite(initial).all():
            raise ValueError("Incorrect initial rotation array")
        rotations = initial.copy()
    children = order[1:]
    links = np.eye(joints)[children] - np.eye(joints)[parents[children]]
    scale = len(markers) / 128
    penalty = bend * scale
    reg = penalty * np.kron(links.T @ links, np.eye(3))
    ids = np.arange(3 * joints)
    for step in range(steps):
        contribution = np.einsum("fjik,mjk->fmji", rotations, basis)
        residual = target - contribution.sum(2)
        jac = -_skew(contribution).transpose(0, 1, 3, 2, 4).reshape(frames, -1, 3 * joints)
        jt = jac.transpose(0, 2, 1)
        normal = jt @ jac + reg
        normal[:, ids, ids] += scale * (0.001 * 0.52 ** step + 0.000012)
        rhs = jt @ residual.reshape(frames, -1, 1)
        relative = rotations[:, children] @ rotations[:, parents[children]].swapaxes(-1, -2)
        rhs -= penalty * (links.T @ _rotation_vectors(relative)).reshape(frames, -1, 1)
        step_vector = np.linalg.solve(normal, rhs).reshape(frames, joints, 3)
        step_vector /= np.maximum(1, np.linalg.norm(step_vector, axis=-1, keepdims=True) / 0.48)
        rotations = _rotations(step_vector) @ rotations
    roots = tracks.mean(1) - height * np.einsum("fjik,jk->fi", rotations, center)
    return replace(skin, rotations=rotations, roots=roots)


def pivot_step(vertices, parents, pose, markers, tracks, anchor, *, stiffness=0.18):
    """Solve a shared, bounded bind correction from the calibration trajectories.

    Moving joint j also moves every descendant's attachment. The derivative
    of the surface w.r.t. its pivot is the subtree mass times R_parent - R_j.
    Root motion absorbs the average translation, so the root pivot stays fixed.
    """
    order, valid = topological_order(parents)
    if not valid or stiffness <= 0 or len(pose.rotations) != len(tracks):
        raise ValueError("Expected a rooted pose and positive stiffness")
    children = order[1:]
    probe = replace(pose, indices=pose.indices[markers], weights=pose.weights[markers])
    _, mass = subtree_weights(probe.indices, probe.weights, parents)
    mass = mass[:, children] - mass[:, children].mean(0)
    basis = rotation_basis(vertices[markers], probe, parents)
    residual = tracks - np.einsum("fjik,mjk->fmi", pose.rotations, basis)
    residual -= residual.mean(1, keepdims=True)
    rot = pose.rotations[:, parents[children]] - pose.rotations[:, children]
    # Kronecker factors avoid materialising a [frames, markers, 3, joints, 3] Jacobian.
    inner = np.einsum("fjik,flin->jkln", rot, rot, optimize=True)
    normal = (inner * (mass.T @ mass)[:, None, :, None]).reshape(3 * len(children), -1)
    rhs = np.einsum("fjik,fmi,mj->jk", rot, residual, mass, optimize=True)
    reg = stiffness * len(tracks) * len(markers) / 128
    rhs += reg * (anchor[children] - pose.pivots[children])
    step = np.linalg.solve(normal + reg * np.eye(len(normal)), rhs.ravel()).reshape(-1, 3)
    delta = pose.pivots[children] + step - anchor[children]
    length = np.linalg.norm(anchor[children] - anchor[parents[children]], axis=-1)
    limit = np.minimum(length * 0.28, 0.04 * np.ptp(vertices[:, 2]))
    delta *= np.minimum(1, limit / np.maximum(np.linalg.norm(delta, axis=-1), 1e-10))[:, None]
    pivots = anchor.copy()
    pivots[children] += delta
    return replace(pose, pivots=pivots)


def surface_markers(vertices, count):
    """Farthest-point samples chosen from geometry alone, with a fixed initial point."""
    if not 3 <= count <= len(vertices) or not np.isfinite(vertices).all():
        raise ValueError("Expected at least three distinct points")
    best = np.full(len(vertices), np.inf)
    result = [int(vertices[:, 2].argmax())]
    for _ in range(count - 1):
        best = np.minimum(best, ((vertices - vertices[result[-1]]) ** 2).sum(1))
        if best.max() <= 1e-10:
            raise ValueError("Too few distinct positions")
        result.append(int(best.argmax()))
    return np.array(result)
