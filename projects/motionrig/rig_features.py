"""Dimensionless local motion and geometry statistics of a predicted skinned mesh.

The inputs are the rest mesh and the proposed rig. All response statistics
describe infinitesimal rotations of that proposal. No pose sample is required.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from .capture_fit import subtree_weights
from .kinematics import topological_order
from .trajectory_skin import compact_support
from .video_fit import shared_vertices


@dataclass(frozen=True)
class Features:
    node: np.ndarray
    polar: np.ndarray
    relation: np.ndarray
    vertex: np.ndarray
    influences: np.ndarray
    allowed: np.ndarray
    base: np.ndarray
    direction: np.ndarray
    remap: np.ndarray


def _barycenter(x, weights, pivots):
    """Weighted support center, spread and total extent for each proposed joint."""
    mass = weights.sum(0)
    fractions = weights / np.maximum(mass, 1.e-12)
    avg = fractions.T @ x
    delta = (avg - pivots) * (mass > 0)[:, None]
    radius = np.sqrt(((fractions.T @ (x**2)) - avg**2).clip(0))
    return mass, delta, radius


def _motion(points, pivots, cumulative, edges, length):
    """Minimize the linearized edge strain for each pivot holding the skin fixed.

    A single affected edge defines a line of zero first-order strain for a
    pivot. Solve the weighted normal equations for their closest common point.
    Normalize each system by the boundary mass so a diffuse boundary does not
    act as evidence for moving a pivot arbitrarily far.
    """
    s, t = edges.T
    direction = (points[s] - points[t]) / length[:, None]
    middle = (points[s] + points[t]) * .5
    boundary = np.abs(cumulative[s] - cumulative[t])
    normal = np.eye(3)[None] - direction[:, :, None] * direction[:, None, :]
    weighted = (boundary / length[:, None])**2
    total = weighted.sum(0)
    matrix = (weighted.T @ normal.reshape(len(s), 9)).reshape(-1, 3, 3)
    column = weighted.T @ np.einsum("eij,ej->ei", normal, middle)
    rhs = column - np.einsum("mij,mj->mi", matrix, pivots)
    ridge = np.eye(3)[None] * (.075 * total + 1.e-6)[:, None, None]
    shift = np.linalg.solve(matrix + ridge, rhs[..., None])[..., 0]
    energy = (
        weighted.T @ np.einsum("ei,eij,ej->e", middle, normal, middle)
        - 2 * (pivots * column).sum(1) + np.einsum("mi,mij,mj->m", pivots, matrix, pivots)
    ).clip(0)
    return boundary, shift, energy, total


def _neighbors(points, edges):
    """Degree-normalized graph used to pool local skin distributions."""
    s, t = edges.T
    node, other = np.r_[s, t], np.r_[t, s]
    count = np.bincount(node, minlength=len(points))
    return csr_matrix((1. / count[node], (node, other)), shape=(len(points), len(points)))


def extract(vertices, faces, parents, skin):
    order, valid = topological_order(parents)
    if not valid or len(vertices) != len(skin.indices) or len(skin.pivots) != len(order):
        raise ValueError("Expected a valid tree and matching skin")
    n = len(parents)
    scale = np.ptp(vertices, axis=0).max()
    origin = (vertices.min(0) + vertices.max(0)) * .5
    if not scale > 0:
        raise ValueError("Expected positive rest extent")
    x, triangles, pose, remap = shared_vertices((vertices - origin) / scale, faces, skin)
    joint = (pose.pivots - origin) / scale
    local, sub = subtree_weights(pose.indices, pose.weights, parents)
    ids, w, allowed, edges = compact_support(x, triangles, pose, parents)
    if not len(edges):
        raise ValueError("No distinct edges")
    s, t = edges.T
    length = np.maximum(np.linalg.norm(x[s] - x[t], axis=1), 1.e-6)
    widths = np.ptp(x, axis=0)
    orient = np.ones_like(joint)
    orient[:, 0] = np.where(joint[:, 0] < 0, -1., 1.)
    parent = np.where(parents < 0, np.arange(n), parents)
    to_parent = np.eye(n)[parent]
    children = to_parent.T.copy()
    children[order[0], order[0]] = 0
    degree = children.sum(1)
    depth = np.zeros(n)
    height = np.zeros(n)
    for k in order[1:]:
        depth[k] = depth[parent[k]] + 1
    for k in order[:0:-1]:
        height[parent[k]] = max(height[parent[k]], height[k] + 1)
    to_child = children / np.maximum(1., degree[:, None])
    link = joint - joint[parent]
    norm = np.linalg.norm(link, axis=1)
    mean_child = to_child @ link
    near, index = cKDTree(x).query(joint, k=min(6, len(x)))
    nearest = cKDTree(joint).query(joint, k=2)[0][:, 1] if n > 1 else np.ones(1)
    node = [
        np.broadcast_to(widths, joint.shape), joint * orient, (parents < 0), np.log1p(degree),
        np.log1p(depth), np.log1p(height), depth / max(1., depth.max()), np.full(n, np.log(n)),
        link * orient, np.log1p(norm * 50), mean_child * orient, np.log1p((to_child @ norm) * 50),
        nearest, near[:, 0], near.mean(1), (x[index].mean(1) - joint) * orient,
        (link * mean_child).sum(1) / np.maximum(1.e-8, norm * np.linalg.norm(mean_child, axis=1)),
    ]
    contact = local.T @ local
    for support in (local, sub, sub * (1. - sub)):
        mass, offset, radius = _barycenter(x, support, joint)
        node.extend([np.log1p(mass / len(x) * 500), offset * orient, radius, support[index, np.arange(n)[:, None]].mean(1)])
    # The motion columns are separate to allow a geometry-only ablation.
    boundary, shift, strain, total = _motion(x, joint, sub, edges, length)
    size, center, wide = _barycenter((x[s] + x[t]) * .5, boundary, joint)
    d2 = ((x[:, None] - joint)**2).sum(2)
    inertia = (sub**2 * d2).mean(0)
    active = np.sqrt((sub**2 * d2).sum(0) / np.maximum(1.e-10, sub.sum(0)))
    polar = [
        np.log1p(size / len(edges) * 1000), np.log1p(total / len(edges)), np.log1p(strain / len(edges) * 500),
        np.log1p(inertia * 1000), active, center * orient, wide, shift * orient,
    ]
    neighbor = _neighbors(x, edges)
    mean = neighbor @ local
    smooth = neighbor @ mean
    coupling = contact + local.T @ mean
    np.fill_diagonal(coupling, 0.)
    coupling /= np.maximum(1.e-8, coupling.sum(1, keepdims=True))
    relation = np.stack([to_parent, to_child, coupling])
    i = np.arange(len(x))[:, None]
    par = parent[ids]
    arm = x[:, None] - joint[ids]
    metric = np.linalg.norm(arm, axis=2)
    cosine = (arm * link[ids]).sum(2) / np.maximum(1.e-8, norm[ids] * metric)
    child = np.linalg.norm(mean_child[ids], axis=2)
    next_cos = (arm * mean_child[ids]).sum(2) / np.maximum(1.e-8, child * metric)
    pieces = [
        w, np.sqrt(w), w * (1. - w), mean[i, ids], smooth[i, ids], mean[i, ids] - w,
        sub[i, ids], local[i, par], sub[i, par], np.log1p(metric * 50), cosine, next_cos,
        np.log1p(norm[ids] * 50), np.log1p(child * 50), np.log1p(degree[ids]),
        np.minimum(metric / np.maximum(norm[ids], .01), 4.),
        np.broadcast_to(local.max(1, keepdims=True), ids.shape),
        np.broadcast_to(mean.max(1, keepdims=True), ids.shape),
    ]
    result = Features(
        np.column_stack(node).astype("f"), np.column_stack(polar).astype("f"), relation.astype("f"),
        np.stack(pieces, axis=2).astype("f"), ids, allowed, w.astype("f"), orient.astype("f"), remap,
    )
    if not all(np.isfinite(v).all() for v in vars(result).values()):
        raise ValueError("Nonfinite predicted rig features")
    return result
