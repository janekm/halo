"""Fit long two-camera motion to a single four-influence rig.

Pose corrections live on overlapping temporal basis functions. The first
frame stays in bind pose. Foreground area, limb centres and attachments are
estimated from images and rest geometry. A contact term opposes sliding on
intervals in which the initializer predicts a stationary support point.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F

from .capture_fit import rotation_basis
from .kinematics import topological_order
from .part_fit import PartTracks
from .schema import BOX_SIZE
from .video_fit import Animation, _occupancy


def temporal_basis(frames, spacing=2):
    if frames < 3 or spacing < 1:
        raise ValueError("Expected a positive spacing and at least three frames")
    t = np.arange(frames)
    centres = np.arange(0, frames + spacing, spacing)
    windows = np.exp(-0.5 * ((t[:, None] - centres) / (0.85 * spacing)) ** 2)
    windows /= windows.sum(1, keepdims=True)
    return windows * np.minimum(1., t / 5.)[:, None]


def rodrigues(vectors):
    """Stable exponential map at the zero initialization, without matrix-exp synchronization."""
    x, y, z = vectors.unbind(-1)
    zero = torch.zeros_like(x)
    k = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).view(*x.shape, 3, 3)
    angle = vectors.norm(dim=-1)[..., None, None] / torch.pi
    unit = torch.eye(3, device=vectors.device, dtype=vectors.dtype)
    return unit + torch.sinc(angle) * k + 0.5 * torch.sinc(angle / 2).square() * (k @ k)


def contact_points(vertices, labels, skin, parents, ground):
    """Choose one sole patch per extremity and anchor only low, slow intervals."""
    groups = []
    points = []
    for label in range(4):
        region = np.flatnonzero(labels == label)
        if len(region) < 5:
            continue
        h = vertices[region, 2]
        patch = region[h <= np.quantile(h, .06)]
        if h.min() > 0.09 * np.ptp(vertices[:, 2]):
            continue
        points.append(patch)
        groups.append(label)
    if not groups:
        return None
    basis = rotation_basis(vertices, skin, parents)
    soles = np.stack([basis[idx].mean(0) for idx in points])
    position = np.einsum("fjik,mjk->fmi", skin.rotations, soles) + skin.roots[:, None]
    speed = np.linalg.norm(np.gradient(position, axis=0), axis=-1)
    anchors = position.copy()
    active = np.zeros(speed.shape)
    for j, patch in enumerate(points):
        rest = np.mean(vertices[patch, 2])
        stationary = (position[:, j, 2] < rest + 13) & (speed[:, j] < 5.5) & (ground < 5.)
        for start, end in np.flatnonzero(np.diff(np.r_[False, stationary, False])).reshape(-1, 2):
            if end - start < 5:
                continue
            anchors[start:end, j] = np.median(position[start:end, j], axis=0)
            anchors[start:end, j, 2] = rest
            active[start:end, j] = np.minimum(1, np.minimum(np.arange(end - start) + 1, np.arange(end - start, 0, -1)) / 3)
    return soles, anchors, active


def refine_sequence(
    vertices, faces, parents, initial: Animation, observations: PartTracks, regions, ground,
    *, marked=True, steps=100, device="cuda", resolution=96, samples=6144, spacing=2,
):
    """Optimize roots and rotations, tying descendants without independent motion."""
    frames = len(initial.roots)
    order, valid = topological_order(parents)
    if (
        not valid or frames < 3 or initial.rotations.shape != (frames, len(parents), 3, 3)
        or regions.shape != (len(vertices),) or ground.shape != (frames,) or steps < 1
        or not np.allclose(initial.rotations[0], np.eye(3), atol=1e-5)
        or not np.allclose(initial.roots[0], initial.pivots[order[0]], atol=1e-5)
    ):
        raise ValueError("A valid tree with synchronized samples and a bind first frame is required")
    fg = observations.masks(len(faces), frames)
    rng = np.random.default_rng(888)
    a, b, c = vertices[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=-1)
    selected = rng.choice(len(faces), size=samples, p=area / area.sum())
    bary = rng.dirichlet(np.ones(3), size=samples)
    active = []
    mapping = np.zeros(len(parents), dtype=int)
    for j in order:
        if parents[j] >= 0 and np.allclose(initial.rotations[:, j], initial.rotations[:, parents[j]], atol=1e-6):
            mapping[j] = mapping[parents[j]]
        else:
            mapping[j] = len(active)
            active.append(j)

    def merge(values):
        reduced = np.zeros((len(values), len(active), 3))
        for j in order:
            reduced[:, mapping[j]] += values[:, j]
        return tensor(reduced.reshape(len(values), -1) / BOX_SIZE).T.contiguous()

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    edges = np.unique(np.sort(faces[:, [[0, 1], [0, 2], [1, 2]]].reshape(-1, 2), axis=1), axis=0)
    if len(edges) > 5000:
        edges = edges[rng.choice(len(edges), 5000, replace=False)]
    first, last = edges.T
    lengths = tensor(np.linalg.norm(vertices[first] - vertices[last], axis=1) / BOX_SIZE)
    basis = rotation_basis(vertices, initial, parents)
    sample_basis = merge(np.einsum("nijk,ni->njk", basis[faces[selected]], bary))
    edge_basis = merge(basis[first] - basis[last])
    vertex_basis = merge(basis)
    parts = observations.objective(selected, device) if marked else None
    target = F.interpolate(tensor(fg).reshape(2 * frames, 1, *fg.shape[-2:]), size=resolution, mode="area")
    scales = (1, 4, 8)
    pyramid = [F.avg_pool2d(target, s) for s in scales]
    feet = contact_points(vertices, regions, initial, parents, ground)
    if feet is not None:
        sole, anchor, valid_frames = feet
        sole, anchor, mass = merge(sole), tensor(anchor / BOX_SIZE), tensor(valid_frames)
    floor = tensor(ground / BOX_SIZE)
    curve = tensor(temporal_basis(frames, spacing))
    base = tensor(initial.rotations[:, active])
    origin = tensor(initial.roots / BOX_SIZE)
    angle = curve.new_zeros(curve.shape[1], 3 * len(active), requires_grad=True)
    offset = curve.new_zeros(curve.shape[1], 3, requires_grad=True)
    optimizer = torch.optim.Adam([{"params": [angle], "lr": .034}, {"params": [offset], "lr": .004}])
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)

    for step in range(steps + 1):
        rotation_delta = (curve @ angle).view(frames, -1, 3)
        rotations = rodrigues(rotation_delta) @ base
        rows = rotations.transpose(1, 2).reshape(frames, 3, -1)
        roots = origin + curve @ offset
        if step == steps:
            break
        points = (rows @ sample_basis).transpose(-1, -2) + roots[:, None]
        rendered = _occupancy(points, resolution)
        objective = 0.
        for i, size in enumerate(scales):
            pred = F.avg_pool2d(rendered, size)
            truth = pyramid[i]
            overlap = (pred * truth).sum((1, 2, 3))
            objective += 1 - (2 * overlap / (pred + truth).sum((1, 2, 3)).clamp_min(1)).mean()
        if parts is not None:
            objective += (2.8 - 1.9 * step / steps) * parts(points)

        min_z = (rows[:, 2] @ vertex_basis).amin(-1) + roots[:, 2]
        contact = min_z - floor
        objective += 3.0 * contact.abs().mean() + 20 * contact.square().mean()
        if feet is not None:
            soles = (rows @ sole).transpose(-1, -2) + roots[:, None]
            slip = ((soles - anchor).square().sum(-1) + .002**2).sqrt()
            objective += 2.1 * (slip * mass).sum() / mass.sum().clamp_min(1)
        stretch = ((rows @ edge_basis).norm(dim=1) - lengths) / lengths.clamp_min(.002)
        objective += (
            .45 * (stretch.square() + .01**2).sqrt().mean()
            + .75 * rotation_delta.square().mean()
            + 4. * (roots - origin).square().mean()
            + 14. * rotations.diff(n=2, dim=0).square().mean()
            + .38 * rotations.diff(dim=0).square().mean()
            + 108. * roots.diff(n=2, dim=0).square().mean()
        )
        optimizer.zero_grad()
        objective.backward()
        optimizer.step()
        decay.step()
    posed = rotations.detach().cpu().double().numpy()[:, mapping]
    result = roots.detach().cpu().double().numpy()
    if not np.isfinite(posed).all() or not np.isfinite(result).all():
        raise ValueError("Nonfinite sequence fit")
    # Exact contact in exported coordinates, even after float32 optimization.
    result *= BOX_SIZE
    heights = np.einsum("fjk,vjk->fv", posed[:, :, 2], basis, optimize=True)
    result[:, 2] = ground - heights.min(1)
    result[0] = initial.roots[0]
    posed[0] = np.eye(3)
    return replace(initial, roots=result, rotations=posed)
