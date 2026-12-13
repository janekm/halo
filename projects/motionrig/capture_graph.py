"""Infer a static skin from sparse motion using the rest mesh's edge graph."""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from .capture_fit import fit_capture, pivot_step
from .motion_skinning import bind_translations
from .trajectory_skin import compact_support
from .video_fit import shared_vertices


def fit_simplex(trajectories, target, start, allowed, ridge):
    """Solve each four-variable regularized least-squares problem on its simplex.

    The optimum is interior to one of at most fifteen faces. Solve the equality
    constraint on each permitted face and keep the best feasible point.
    """
    rows, count = start.shape
    if (
        not 1 <= count <= 4 or ridge <= 0 or not len(trajectories)
        or trajectories.shape != (len(target), rows, count, 3)
        or target.shape != (len(trajectories), rows, 3)
        or allowed.shape != start.shape or not allowed.any(1).all()
    ):
        raise ValueError("Expected a nonempty permitted support on each vertex")
    hessian = np.einsum("tvik,tvjk->vij", trajectories, trajectories) / len(target) + np.eye(count) * ridge
    rhs = np.einsum("tvik,tvk->vi", trajectories, target) / len(target) + ridge * start
    result = np.zeros_like(start, dtype=float)
    best = np.full(rows, np.inf)
    for size in range(1, count + 1):
        for group in combinations(range(count), size):
            ids = np.flatnonzero(allowed[:, group].all(1))
            if not len(ids):
                continue
            system = np.ones((len(ids), size + 1, size + 1))
            system[:, -1, -1] = 0
            system[:, :-1, :-1] = hessian[ids][:, group][:, :, group]
            b = np.ones((len(ids), size + 1))
            b[:, :-1] = rhs[ids][:, group]
            weights = np.linalg.solve(system, b[..., None])[:, :-1, 0]
            cost = np.einsum("vi,vij,vj->v", weights, system[:, :-1, :-1], weights)
            cost -= 2 * np.einsum("vi,vi->v", weights, b[:, :-1])
            keep = (cost < best[ids]) & (weights.min(1) >= -1e-9)
            row = ids[keep]
            best[row] = cost[keep]
            result[row] = 0
            result[np.ix_(row, group)] = weights[keep]
    if not np.isfinite(best).all():
        raise ValueError("No finite solution on permitted support")
    return result.clip(0, 1)


def graph_skin(vertices, faces, parents, motion, markers, tracks, *, ridge=.02, tether=.14, strength=5.):
    """Combine marker residuals with rotation-predicted edges, then fit four weights.

    An edge should roughly follow the average of its endpoint rotations. Solve
    a regularized Poisson problem for corrections to the animated surface at
    all frames, using the same factorization. Regress the resulting displacement
    field onto candidate joint trajectories from the original and adjacent skin.
    """
    scale = np.ptp(vertices, axis=0).max()
    points, triangles, pose, remap = shared_vertices(vertices, faces, motion)
    if (
        scale <= 0 or tether <= 0 or ridge <= 0 or strength < 0 or not len(markers)
        or np.min(markers) < 0 or np.max(markers) >= len(vertices)
        or tracks.shape != (len(motion.rotations), len(markers), 3)
        or len(np.unique(remap[markers])) != len(markers) or not np.isfinite(tracks).all()
    ):
        raise ValueError("Expected distinct synchronized observations and positive regularization")
    support, weights, allowed, edges = compact_support(points, triangles, pose, parents)
    if not len(edges):
        raise ValueError("Missing surface connectivity")
    n = len(points)
    s, t = edges.T
    edge = points[s] - points[t]
    length = np.linalg.norm(edge, axis=1)
    weight = 1 / (1 + (length / np.median(length)) ** 2)
    difference = coo_matrix(
        (np.tile([1., -1.], len(edges)), (np.repeat(np.arange(len(edges)), 2), edges.ravel())),
        shape=(len(edges), n),
    ).tocsr()
    rotations = pose.rotations
    shift = bind_translations(pose.pivots, parents, rotations, pose.roots)
    locations = np.einsum("fnjkl,nl->fnjk", rotations[:, support], points) + shift[:, support]
    surface = np.einsum("fnjk,nj->fnk", locations, weights)
    linear = np.einsum("fnjkl,nj->fnkl", rotations[:, support], weights)
    direction = np.einsum("fnkl,nl->fnk", .5 * (linear[:, s] + linear[:, t]), edge)
    residual = direction - surface[:, s] + surface[:, t]
    sensors = remap[markers]
    diagonal = np.full(n, float(tether))
    diagonal[sensors] += strength
    weighted = difference.T @ diags(weight)
    system = splu((weighted @ difference + diags(diagonal)).tocsc())
    rhs = weighted @ residual.transpose(1, 0, 2).reshape(len(s), -1)
    rhs[sensors] += strength * (tracks - surface[:, sensors]).transpose(1, 0, 2).reshape(len(sensors), -1)
    delta = system.solve(rhs).reshape(n, len(tracks), 3).transpose(1, 0, 2)
    solved = fit_simplex((locations - surface[:, :, None]) / scale, delta / scale, weights, allowed, ridge**2)
    return replace(motion, indices=support[remap], weights=solved[remap])


def adjust_pivots(vertices, parents, skin, markers, tracks, *, stiffness=.12, iterations=5):
    """Alternate fixed-motion pivot corrections and a refit of calibration poses."""
    motion = fit_capture(vertices, parents, skin, markers, tracks)
    for _ in range(iterations):
        adjusted = pivot_step(vertices, parents, motion, markers, tracks, skin.pivots, stiffness=stiffness)
        motion = fit_capture(vertices, parents, adjusted, markers, tracks, steps=6, initial=motion.rotations)
    return motion


def calibrate_graph(vertices, faces, parents, prior, markers, tracks):
    first = adjust_pivots(vertices, parents, prior, markers, tracks)
    skin = graph_skin(vertices, faces, parents, first, markers, tracks)
    return adjust_pivots(vertices, parents, skin, markers, tracks, stiffness=.23, iterations=3)
