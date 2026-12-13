"""Coarse two-camera alignment before local silhouette and skin fitting.

The projected-quantile objective uses the sliced Wasserstein construction
(Bonneel, Rabin, Peyré and Pfister, 2015). It sees foreground on both sides
of a large motion even when a local coverage loss has no overlap.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from .capture_fit import rotation_basis
from .kinematics import topological_order
from .schema import BOX_SIZE, Z_MAX_VIEW
from .video_fit import film_masks


def projections(masks, size=1024, angles=16):
    """Compute equally spaced quantiles along lines in each calibrated image."""
    if (
        masks.ndim != 4 or masks.shape[0] != 2 or not masks.shape[1] or masks.shape[2] != masks.shape[3]
        or size < 4 or angles < 2 or not masks.any((2, 3)).all()
    ):
        raise ValueError("Each sample needs both orthographic masks")
    theta = np.arange(angles) * (np.pi / angles)
    directions = np.stack([np.cos(theta), np.sin(theta)])
    quantiles = (np.arange(size) + .5) / size
    output = np.empty((*masks.shape[:2], angles, size))
    for i, frames in enumerate(masks):
        for t, mask in enumerate(frames):
            y, x = (np.column_stack(np.nonzero(mask)) + .5).T / mask.shape[0]
            projected = np.stack([x, Z_MAX_VIEW / BOX_SIZE - y], 1) @ directions
            output[i, t] = np.quantile(projected, quantiles, axis=0).T
    return directions, output


def _turn(delta):
    """Cayley rotation with identity at zero and unit derivative there."""
    x, y, z = delta.unbind(-1)
    zero = torch.zeros_like(x)
    cross = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*delta.shape[:-1], 3, 3)
    return torch.eye(3, device=delta.device, dtype=delta.dtype) + (cross + .5 * (cross @ cross)) / (
        1 + .25 * delta.square().sum(-1)[..., None, None]
    )


def transport_pose(vertices, faces, parents, pose, film, *, device, steps=96, samples=1024):
    """Fit only rotations and root shift. No external tracks or semantic labels."""
    order, valid = topological_order(parents)
    if not valid or steps < 1 or len(pose.roots) < 2:
        raise ValueError("Expected a motion on a tree")
    a, b, c = vertices[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if area.sum() <= 0 or not np.isfinite(area).all():
        raise ValueError("Expected nondegenerate geometry")
    directions, target = projections(film_masks(film, len(pose.roots)), size=samples)
    rng = np.random.default_rng(42)
    tri = faces[rng.choice(len(faces), samples, p=area / area.sum())]
    bary = rng.dirichlet(np.ones(3), size=samples)
    basis = rotation_basis(vertices, pose, parents)
    blend = np.einsum("mc,mcjk->mjk", bary, basis[tri])

    def tensor(value):
        return torch.as_tensor(value, device=device, dtype=torch.float32)

    axes = tensor(directions)
    quantiles = tensor(target)
    matrix = tensor(blend.reshape(samples, -1) / BOX_SIZE)
    rotation = tensor(pose.rotations)
    root = tensor(pose.roots / BOX_SIZE)
    child = torch.as_tensor(order[1:], dtype=torch.long, device=device)
    parent = torch.as_tensor(parents[order[1:]], dtype=torch.long, device=device)
    delta = torch.zeros_like(rotation[..., 0], requires_grad=True)
    shift = torch.zeros_like(root, requires_grad=True)
    optimizer = torch.optim.Adam([{"params": [delta], "lr": .065}, {"params": [shift], "lr": .027}])
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    for _ in range(steps):
        fitted = _turn(delta) @ rotation
        points = (fitted.transpose(1, 2).flatten(2) @ matrix.T).transpose(1, 2) + (root + shift)[:, None]
        images = torch.stack([points[..., [0, 2]], points[..., [1, 2]]])
        sorted_values = (images @ axes).transpose(-1, -2).sort(dim=-1).values
        discrepancy = sorted_values - quantiles
        # Include the tails to keep small extremities, and an L1 term for precise placement.
        loss = 65 * discrepancy.square().mean() + (discrepancy.square() + .004**2).sqrt().mean()
        relative = fitted[:, child] - fitted[:, parent]
        if len(child):
            loss = loss + .019 * relative.square().mean()
        loss = loss + .005 * delta.square().mean() + .007 * delta.diff(dim=0).square().mean()
        loss = loss + .014 * shift.diff(dim=0).square().mean() + 1.2 * (-points[..., 2]).relu().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        decay.step()
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite transport solution")
    return replace(
        pose, rotations=(_turn(delta.detach()) @ rotation).cpu().double().numpy(),
        roots=(root + shift.detach()).cpu().double().numpy() * BOX_SIZE,
    )
