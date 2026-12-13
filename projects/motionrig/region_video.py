"""Two-camera registration from visible colour patches on an unrigged surface.

Patch IDs come from rest geometry. They are persistent paint, not a skeleton or
a point tracker. The registration sees RGB pixels after visibility testing.
"""

from __future__ import annotations

import colorsys
from dataclasses import replace

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .capture_fit import rotation_basis
from .film_transport import _turn
from .kinematics import topological_order
from .part_fit import PartTracks, decode_parts
from .schema import BOX_SIZE, Z_MAX_VIEW
from .view_tracks import raster

PALETTE = np.rint([np.multiply(colorsys.hsv_to_rgb(k / 10, .88, .94), 255) for k in range(10)]).astype("uint8")


def paint(vertices, faces):
    """Area-weighted Voronoi regions, shared by every view, clip and method."""
    a, b, c = vertices[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=-1)
    centers = (a + b + c) / 3
    if np.sum(area > 0) < len(PALETTE) or not np.isfinite(centers).all():
        raise ValueError("Not enough nondegenerate triangles")
    points, index = np.unique(vertices, axis=0, return_inverse=True)
    # Connect each face through its three corners, welding exact seam duplicates.
    ids = np.repeat(np.arange(len(faces)) + len(points), 3)
    lengths = np.linalg.norm((vertices[faces] - centers[:, None]).reshape(-1, 3), axis=1)
    shape = (len(faces) + len(points),) * 2
    geometry = csr_matrix((lengths, (ids, index.reshape(-1)[faces.ravel()])), shape=shape)

    def distance(i):
        along = dijkstra(geometry, indices=len(points) + i, directed=False)[len(points) :]
        direct = np.linalg.norm(centers - centers[i], axis=1)
        # Accessories and separate clothing panels need a finite fallback.
        return np.minimum(along, 3.5 * direct)

    nearest = np.full(len(faces), np.inf)
    sites = [int(np.argmax(np.where(area > 0, centers[:, 2], -np.inf)))]
    for _ in range(len(PALETTE) - 1):
        nearest = np.minimum(nearest, distance(sites[-1]))
        sites.append(int(np.argmax(nearest * (area > 0))))
    for _ in range(4):
        labels = np.stack([distance(i) for i in sites]).argmin(axis=0)
        mass = (labels[None] == np.arange(len(sites))[:, None]) * area
        if not (mass.sum(1) > 0).all():
            raise ValueError("Empty paint region")
        mean = (mass @ centers) / mass.sum(1, keepdims=True)
        error = np.linalg.norm(centers[None] - mean[:, None], axis=2)
        sites = np.where(mass > 0, error, np.inf).argmin(axis=1)
    return labels


def _panel(vertices, faces, labels, side, size):
    return raster(vertices, faces, PALETTE[labels], side, size, interpolate=False)


def render_panels(surface, faces, labels, size=192):
    if len(faces) != len(labels) or labels.min() < 0 or labels.max() >= len(PALETTE):
        raise ValueError("Expected one colour per triangle")
    return np.stack([[_panel(points, faces, labels, side, size) for points in surface] for side in (False, True)])


def observations(panels, labels, marked):
    visible = decode_parts(panels, PALETTE)
    if not marked:
        visible = np.where(visible == -2, -2, -1)
        labels = np.full_like(labels, -1)
    return PartTracks(labels, visible)


def patch_targets(tracks):
    """Observed centres and projected widths along four axes with visibility weights."""
    size = tracks.labels.shape[-1]
    coords = (np.arange(size) + .5) / size
    x, z = np.meshgrid(coords, Z_MAX_VIEW / BOX_SIZE - coords)
    angles = np.arange(4) * np.pi / 4
    axes = np.array([np.cos(angles), np.sin(angles)])
    features = np.stack([x.ravel(), z.ravel()], 1) @ axes
    masks = tracks.labels[..., None, :, :] == np.unique(tracks.face_parts)[:, None, None]
    counts = masks.sum((-1, -2))
    weight = counts / np.maximum(counts.max(axis=(0, 1)), 1)
    weight[counts < max(8, size**2 * .0004)] = 0
    distribution = masks.reshape(*counts.shape, -1) / np.maximum(counts[..., None], 1)
    mean = distribution @ features
    deviation = np.sqrt(np.maximum(distribution @ features**2 - mean**2, 0))
    # A right and a front camera can hide different sections of the same part.
    # A large disagreement in vertical centroid weakens both observations.
    gap = np.abs(mean[0, ..., 2] - mean[1, ..., 2])
    weight[:, (weight > .15).all(0)] *= np.minimum(1., .045 / np.maximum(.001, gap[(weight > .15).all(0)]))
    return axes, mean, deviation, weight


def register_patches(vertices, faces, parents, pose, tracks, *, device, steps=80):
    """Fit regional centres and widths before local silhouette descent.

    Integrate the first two moments of each rest triangle under linear skinning.
    The integration uses closed-form barycentric moments. The camera provides
    partial projected areas, so the fit is a robust initializer only.
    """
    order, valid = topological_order(parents)
    if not valid or steps < 1 or tracks.face_parts.min() < 0:
        raise ValueError("Expected a tree, positive budget and fully painted surface")
    tracks.masks(len(faces), len(pose.roots))
    region = np.unique(tracks.face_parts)
    a, b, c = vertices[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    masses = (region[:, None] == tracks.face_parts[None]) * area
    if not (masses.sum(1) > 0).all():
        raise ValueError("Degenerate patch")
    # Reduce the first two moments to small matrices before the iterative fit.
    basis = rotation_basis(vertices, pose, parents).reshape(len(vertices), -1) / BOX_SIZE
    linear, quadratic = [], []
    for row in masses:
        mask = row > 0
        tri = basis[faces[mask]]
        weights = row[mask] / row.sum()
        mu = np.einsum("i,ijk->k", weights, tri) / 3
        tri -= mu
        # Uniform barycentric second moments are 1/6 on the diagonal and 1/12 off it.
        terms = np.concatenate([tri, tri.sum(1, keepdims=True)], axis=1)
        factor = (terms * np.sqrt(weights[:, None, None] / 12)).reshape(-1, basis.shape[-1])
        linear.append(mu)
        quadratic.append(factor.T @ factor)

    def tensor(array):
        return torch.as_tensor(array, dtype=torch.float32, device=device)

    centers, covariance = tensor(np.stack(linear)), tensor(np.stack(quadratic))
    axes, obs, spread, reliability = map(tensor, patch_targets(tracks))
    reliability = reliability / reliability.sum().clamp_min(1.)
    init = tensor(pose.rotations)
    root = tensor(pose.roots / BOX_SIZE)
    angle = torch.zeros_like(init[..., 0], requires_grad=True)
    shift = torch.zeros_like(root, requires_grad=True)
    u = torch.as_tensor(order[1:], device=device)
    v = torch.as_tensor(parents[order[1:]], device=device)
    opt = torch.optim.Adam([{"params": [angle], "lr": .078}, {"params": [shift], "lr": .024}])
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for _ in range(steps):
        rotations = _turn(angle) @ init
        mat = rotations.transpose(-1, -2).flatten(1, 2)
        mean = centers @ mat + (root + shift)[:, None]
        projected = torch.stack([mean[..., [0, 2]], mean[..., [1, 2]]]) @ axes
        # Compute the 3x3 covariance before projection so both views use the same shape.
        cov = mat[:, None].transpose(-1, -2) @ (covariance @ mat[:, None])
        planes = torch.stack([cov[..., [i, 2], :][..., [i, 2]] for i in (0, 1)])
        widths = ((planes @ axes) * axes).sum(-2).clamp_min(1.e-7).sqrt()
        diff = ((projected - obs).square() + .004**2).sqrt() + .67 * ((widths - spread).square() + .003**2).sqrt()
        loss = (diff.mean(-1) * reliability).sum() + .001 * angle.square().mean()
        if len(u):
            loss = loss + .01 * (rotations[:, u] - rotations[:, v]).square().mean()
        if len(angle) > 1:
            loss = loss + .002 * angle.diff(dim=0).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        lr.step()
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite material alignment")
    return replace(
        pose, rotations=(_turn(angle.detach()) @ init).cpu().numpy().astype(float),
        roots=(root + shift.detach()).cpu().numpy().astype(float) * BOX_SIZE,
    )
