"""Fit a single sparse linear-blend skin to corresponding animated surfaces."""

from __future__ import annotations

import numpy as np

from .kinematics import topological_order


def _project_simplex(weights: np.ndarray) -> np.ndarray:
    ordered = np.sort(weights, axis=1)[:, ::-1]
    counts = np.arange(1, ordered.shape[1] + 1)
    offsets = (np.cumsum(ordered, axis=1) - 1.0) / counts
    active = np.sum(ordered > offsets, axis=1) - 1
    return np.maximum(weights - offsets[np.arange(len(weights)), active, None], 0.0)


def fit_skin_weights(
    vertices: np.ndarray,
    joint_indices: np.ndarray,
    initial_weights: np.ndarray,
    rotations: np.ndarray,
    translations: np.ndarray,
    target_vertices: np.ndarray,
    *,
    prior: float = 0.01,
    iterations: int = 160,
) -> np.ndarray:
    """Fit top-four weights with fixed pivots, joint transforms and influence support.

    Target frames must correspond vertex-for-vertex to the rest mesh. The
    dimensionless prior is scaled by each vertex's observed separation between
    candidate bone transforms. Rest-only evidence preserves the initial weights.
    """
    initial = np.asarray(initial_weights, dtype=np.float64)
    if (
        initial.shape != joint_indices.shape
        or initial.ndim != 2
        or not 1 <= initial.shape[1] <= 4
        or len(initial) != len(vertices)
        or translations.ndim != 3
        or translations.shape[2] != 3
        or rotations.shape != (*translations.shape, 3)
        or target_vertices.shape != (len(rotations), len(vertices), 3)
        or len(rotations) == 0
        or not np.isfinite(prior)
        or prior < 0.0
        or not all(np.all(np.isfinite(a)) for a in (vertices, rotations, translations, target_vertices))
        or iterations < 1
    ):
        raise ValueError("Expected sparse per-vertex influences and corresponding posed surfaces")
    if (
        not np.issubdtype(joint_indices.dtype, np.integer)
        or np.any(joint_indices < 0)
        or np.any(joint_indices >= rotations.shape[1])
        or not np.all(np.isfinite(initial))
        or np.any(initial < 0)
        or not np.allclose(initial.sum(axis=1), 1)
    ):
        raise ValueError("Expected valid joint IDs and nonnegative normalized weights")

    # Center each frame at its first candidate. Translation of an entire
    # character then cancels exactly because the weights sum to one.
    posed = np.einsum("fvkij,vj->fvki", rotations[:, joint_indices], vertices)
    posed += translations[:, joint_indices]
    reference = posed[:, :, :1].copy()
    posed -= reference
    targets = target_vertices - reference[:, :, 0]
    gram = np.einsum("fvki,fvli->vkl", posed, posed)
    rhs = np.einsum("fvki,fvi->vk", posed, targets)
    scale = np.abs(gram).sum(axis=2).max(axis=1)
    penalty = prior * scale
    gram += penalty[:, None, None] * np.eye(initial.shape[1])
    rhs += penalty[:, None] * initial
    step = 1.0 / np.maximum(scale + penalty, 1e-12)

    weights = initial.copy()
    accelerated = weights
    for iteration in range(iterations):
        gradient = np.einsum("vkl,vl->vk", gram, accelerated) - rhs
        updated = _project_simplex(accelerated - step[:, None] * gradient)
        accelerated = updated + (iteration / (iteration + 3)) * (updated - weights)
        weights = updated
    return weights


def bind_translations(
    pivots: np.ndarray,
    parents: np.ndarray,
    rotations: np.ndarray,
    root_positions: np.ndarray,
) -> np.ndarray:
    """Compute skin translations from world bone rotations and fixed root motion."""
    order, valid = topological_order(parents)
    if not valid:
        raise ValueError("Joint parents must form a single rooted tree")
    posed = np.empty((len(rotations), len(pivots), 3))
    for joint in order:
        parent = parents[joint]
        if parent < 0:
            posed[:, joint] = root_positions
        else:
            offset = pivots[joint] - pivots[parent]
            posed[:, joint] = posed[:, parent] + rotations[:, parent] @ offset
    return posed - np.einsum("fjik,jk->fji", rotations, pivots)


def fit_bind_pivots(
    vertices: np.ndarray,
    joint_indices: np.ndarray,
    weights: np.ndarray,
    pivots: np.ndarray,
    parents: np.ndarray,
    rotations: np.ndarray,
    root_positions: np.ndarray,
    target_vertices: np.ndarray,
    *,
    max_shift: float,
    prior: float = 0.025,
) -> np.ndarray:
    """Fit bounded bind-pivot offsets from corresponding surfaces and fixed rotations."""
    translations = bind_translations(pivots, parents, rotations, root_positions)
    posed = np.einsum("fvkij,vj->fvki", rotations[:, joint_indices], vertices)
    posed += translations[:, joint_indices]
    residual = target_vertices - np.einsum("fvki,vk->fvi", posed, weights)

    # A pivot affects its entire subtree through the difference between
    # its parent's rotation and its own. The root trajectory is fixed.
    free = np.flatnonzero(parents >= 0)
    if len(free) == 0:
        return pivots.copy()
    ancestors = np.zeros((len(parents), len(parents)), dtype=np.float64)
    for joint in free:
        ancestor = joint
        while parents[ancestor] >= 0:
            ancestors[joint, ancestor] = 1.0
            ancestor = parents[ancestor]
    masses = np.einsum("vk,vkj->vj", weights, ancestors[joint_indices][:, :, free])
    rotation_change = rotations[:, parents[free]] - rotations[:, free]
    design = np.einsum("vj,fjik->fvijk", masses, rotation_change).reshape(-1, 3 * len(free))
    hessian = design.T @ design
    penalty = prior * max(float(np.trace(hessian) / len(hessian)), 1e-8)
    hessian += penalty * np.eye(len(hessian))
    shifts = np.linalg.solve(hessian, design.T @ residual.reshape(-1)).reshape(-1, 3)
    norms = np.linalg.norm(shifts, axis=1, keepdims=True)
    result = pivots.copy()
    result[free] += shifts * np.minimum(1.0, max_shift / np.maximum(norms, 1e-8))
    return result
