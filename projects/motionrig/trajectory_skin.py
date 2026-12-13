"""Optimize one bind pose and one sparse skin over several motion sequences.

The loss penalizes deformed edges and nonrigid changes of local shape. Its
reference is the animated surface of the input rig at the supplied rotations.
No target geometry or joint correspondence is used. Mesh seams share weights.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from .kinematics import topological_order
from .video_fit import shared_vertices


def compact_support(vertices, faces, pose, parents):
    """Fill empty slots from adjacent skin distributions, never from arbitrary padding."""
    edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    dense = np.zeros((len(vertices), len(parents)))
    np.add.at(dense, (np.arange(len(vertices))[:, None], pose.indices), pose.weights)
    neighbour = np.zeros_like(dense)
    i, j = edges.T
    np.add.at(neighbour, i, dense[j])
    np.add.at(neighbour, j, dense[i])
    neighbour /= np.maximum(1, neighbour.sum(1, keepdims=True))
    order = np.argsort(-np.where(dense > 0, 2 + dense, neighbour), axis=1, kind="stable")[:, :4]
    values = np.take_along_axis(dense, order, axis=1)
    valid = (values > 0) | (np.take_along_axis(neighbour, order, axis=1) > 1e-4)
    if not np.allclose(values.sum(1), 1, atol=1e-5):
        raise ValueError("Expected normalized support with at most four influences")
    return order, values, valid, edges


def simplex(values, allowed):
    """Euclidean projection on the permitted faces of a probability simplex."""
    values = values.masked_fill(~allowed, -torch.inf)
    sorted_values = values.sort(dim=1, descending=True).values
    sizes = torch.arange(1, values.shape[1] + 1, device=values.device)
    threshold = (sorted_values.cumsum(1) - 1) / sizes
    count = (sorted_values > threshold).sum(1, keepdim=True)
    return (values - threshold.gather(1, count - 1)).clamp_min(0)


def trajectory_skin(
    vertices, faces, parents, motion, *, device, steps=120, tether=110., fit_pivots=True, rigidity=.25,
):
    """Use projected sparse-weight updates while preserving the incoming motion."""
    order, valid = topological_order(parents)
    scale = np.ptp(vertices, axis=0).max()
    if (
        not valid or steps < 1 or scale <= 0 or not len(motion.rotations)
        or motion.rotations.shape != (len(motion.roots), len(parents), 3, 3) or tether <= 0 or rigidity < 0
    ):
        raise ValueError("Invalid trajectory fitting problem")
    vertices, faces, pose, remap = shared_vertices(vertices, faces, motion)
    idx, weights, valid_slots, edges = compact_support(vertices, faces, pose, parents)
    if not len(edges):
        raise ValueError("No edges after seam sharing")

    def tensor(data):
        return torch.as_tensor(data, dtype=torch.float32, device=device)

    paths = np.zeros((len(order), len(order)))
    bounds = np.zeros(len(order))
    for j in order[1:]:
        paths[j] = paths[parents[j]]
        paths[j, j] = 1
        length = np.linalg.norm(pose.pivots[j] - pose.pivots[parents[j]]) / scale
        bounds[j] = min(.027, .17 * length)
    paths = tensor(paths)
    bounds = tensor(bounds)[:, None]
    parent = torch.as_tensor(np.maximum(parents, 0), dtype=torch.long, device=device)
    rotation = tensor(pose.rotations)
    r_parent = rotation[:, parent]
    pivots = tensor((pose.pivots - pose.pivots[order[0]]) / scale)
    v = tensor((vertices - pose.pivots[order[0]]) / scale)
    initial = tensor(weights)
    support = torch.as_tensor(idx, dtype=torch.long, device=device)
    allowed = torch.as_tensor(valid_slots, dtype=torch.bool, device=device)
    i, j = torch.as_tensor(edges, dtype=torch.long, device=device).T
    e = v[i] - v[j]
    length = e.norm(dim=-1)
    denominator = length.clamp_min(.002)
    # Terms R_j v are fixed. Translations are the only articulated terms that
    # depend on the bind correction. Common root translation cancels in both losses.
    local = (rotation[:, support] @ v[None, :, None, :, None]).squeeze(-1)

    def positions(w, points):
        offset = points - points[parent]
        world = paths @ (r_parent @ offset[..., None]).squeeze(-1)
        shift = world - (rotation @ points[..., None]).squeeze(-1)
        return ((local + shift[:, support]) * w[None, :, :, None]).sum(2)

    reference = positions(initial, pivots)
    nearest = support[torch.arange(len(v), device=device), initial.argmax(1)]
    rotated_edge = ((rotation[:, nearest[i]] + rotation[:, nearest[j]]) @ (e * .5)[..., None]).squeeze(-1)
    w = initial.clone().requires_grad_()
    shift = torch.zeros_like(pivots, requires_grad=fit_pivots)
    settings = [{"params": [w], "lr": .024}]
    if fit_pivots:
        settings.append({"params": [shift], "lr": .041})
    optimizer = torch.optim.Adam(settings)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    for _ in range(steps):
        points = pivots + bounds * shift.tanh()
        new = positions(w, points)
        edge = new[:, i] - new[:, j]
        relative = (edge.norm(dim=2) - length) / denominator
        shape = ((edge - rotated_edge) / denominator[None, :, None]).square().sum(-1)
        # Robust linear term and a light quadratic tail. The trajectory tether
        # prevents solving the problem by merging all motion into the torso.
        strain = (relative.square() + .012**2).sqrt() + .13 * relative.square()
        error = (new - reference).square().sum(-1)
        objective = (
            strain.mean() + rigidity * (shape + .03**2).sqrt().mean()
            + tether * error.mean() + .007 * (w - initial).square().sum(1).mean()
            + .003 * shift.tanh().square().mean()
        )
        optimizer.zero_grad()
        objective.backward()
        # Remove the common gradient normal to the sum-to-one constraint before
        # Adam estimates its second moment on each candidate influence.
        with torch.no_grad():
            w.grad -= (w.grad * allowed).sum(1, keepdim=True) / allowed.sum(1, keepdim=True)
        optimizer.step()
        with torch.no_grad():
            w.copy_(simplex(w, allowed))
        decay.step()
    points = (pivots + bounds * shift.tanh()).detach().cpu().double().numpy() * scale + pose.pivots[order[0]]
    solution = w.detach().cpu().double().numpy()
    if not np.isfinite(points).all() or not np.allclose(solution.sum(1), 1, atol=1e-5):
        raise ValueError("Failed to optimize the trajectory skin")
    return replace(motion, pivots=points if fit_pivots else motion.pivots, indices=idx[remap], weights=solution[remap])
