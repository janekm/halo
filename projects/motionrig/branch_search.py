"""Discrete limb swings for poses outside the local silhouette fit's capture range."""

from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F

from .kinematics import topological_order
from .motion_skinning import bind_translations
from .schema import BOX_SIZE, Z_MAX_VIEW


def _swings(degrees):
    # Rotate about world axes. The first proposal always leaves the branch unchanged.
    angle = np.deg2rad(degrees)
    rotations = [np.eye(3)]
    for axis in np.eye(3):
        skew = np.cross(axis, np.eye(3))
        for a in angle:
            rotations.append(np.eye(3) + np.sin(a) * skew + (1 - np.cos(a)) * (skew @ skew))
    return np.array(rotations)


def _sequence(cost, swings):
    """Choose a temporally coherent sequence of corrections with dynamic programming."""
    distance = np.square(swings[:, None] - swings).sum(axis=(-2, -1)) / 8
    transition = 0.008 * distance
    score = cost[0]
    previous = []
    for frame in cost[1:]:
        paths = score[:, None] + transition
        previous.append(paths.argmin(0))
        score = frame + paths.min(0)
    chosen = [score.argmin()]
    for path in reversed(previous):
        chosen.append(path[chosen[-1]])
    return np.asarray(chosen[::-1])


def search_branches(vertices, faces, parents, initial, masks):
    """Compare the proposal to rest, then explore coherent swings of each unbranched chain.

    Only the projected surface is scored. Candidate transforms rotate a joint's entire
    subtree about its current pivot, preserving every bone length and descendant local
    rotation. Barycentric samples retain mixed influences at branch boundaries.
    """
    order, valid = topological_order(parents)
    frames = len(initial.roots)
    if not valid or frames < 2 or masks.ndim != 4 or masks.shape[:2] != (2, frames):
        raise ValueError("Expected a rooted skeleton and paired camera masks")
    visible = masks.any(axis=(-2, -1)).T
    if not visible.any(axis=1).all():
        raise ValueError("Missing silhouettes for a frame")
    size = 56
    target = F.interpolate(torch.as_tensor(masks, dtype=torch.float32), size=(size, size), mode="area")
    target = (target.numpy().transpose(1, 0, 2, 3) > 0.35).reshape(frames, 2, -1)
    rng = np.random.default_rng(724)
    a, b, c = vertices[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if not area.sum() > 0:
        raise ValueError("Empty rest surface")
    triangles = faces[rng.choice(len(faces), size=3072, p=area / area.sum())]
    blend = rng.dirichlet(np.ones(3), len(triangles))
    # Each sample is a linear combination of the joint transforms. Cache its
    # homogeneous rest vector per joint so evaluating a branch needs only a matmul.
    weights = np.zeros((len(vertices), len(parents)))
    np.add.at(weights, (np.arange(len(vertices))[:, None], initial.indices), initial.weights)
    homogeneous = np.column_stack((vertices, np.ones(len(vertices))))
    basis = np.einsum("si,sij,sik->sjk", blend, weights[triangles], homogeneous[triangles])

    def project(rotations, roots):
        translation = bind_translations(initial.pivots, parents, rotations, roots)
        transforms = np.concatenate((rotations, translation[..., None]), axis=-1)
        return basis.reshape(len(basis), -1) @ transforms.transpose(0, 1, 3, 2).reshape(frames, -1, 3)

    def error(points):
        # [frame, candidate, sample, xyz]. Empty camera panels carry no weight.
        xyz = points * (size / BOX_SIZE)
        xy = np.floor(xyz[..., :2]).astype(int)
        height = np.floor(Z_MAX_VIEW * size / BOX_SIZE - xyz[..., 2:3]).astype(int)
        valid_pixel = (xy >= 0) & (xy < size) & (height >= 0) & (height < size)
        index = np.where(valid_pixel, xy + size * height, size * size).swapaxes(-1, -2)
        pred = np.zeros((*index.shape[:-1], size * size + 1), dtype=bool)
        np.put_along_axis(pred, index, True, axis=-1)
        pred = pred[..., :-1]
        overlap = (pred & target[:, None]).sum(-1)
        total = pred.sum(-1) + target[:, None].sum(-1)
        dice = 2 * overlap.sum(-1) / (total * visible[:, None]).sum(-1).clip(min=1)
        # Emphasize foreground unexplained by the rest pose in both views.
        gained = (pred & target[:, None] & ~baseline[:, None]).sum((-1, -2))
        dice += 2 * gained / target.sum((-1, -2))[:, None].clip(min=1)
        return -dice

    rotations = initial.rotations.copy()
    roots = initial.roots.copy()
    pivots = initial.pivots
    rest_rotations = np.broadcast_to(np.eye(3), rotations.shape)
    rest_roots = np.broadcast_to(pivots[order[0]], roots.shape)

    def contribution(subtree, origin, translation):
        local = np.concatenate((rotations[:, subtree], (translation[:, subtree] - origin[:, None])[..., None]), -1)
        return basis[:, subtree].reshape(len(basis), -1) @ local.transpose(0, 1, 3, 2).reshape(frames, -1, 3)

    options = np.stack([project(rotations, roots), project(rest_rotations, rest_roots)], axis=1)
    ref = torch.as_tensor(options[:, 1].copy())
    pix = torch.stack((ref[..., [0, 2]], ref[..., [1, 2]]), dim=1)
    pix[..., 1] = Z_MAX_VIEW - pix[..., 1]
    pix = (pix * size / BOX_SIZE).long().clamp(0, size - 1)
    density = torch.zeros(frames, 2, size * size)
    density.scatter_(2, pix[..., 0] + size * pix[..., 1], 1)
    baseline = F.max_pool2d(density.reshape(frames, 2, size, size), 3, 1, 1).reshape(frames, 2, -1).numpy() > 0
    use_rest = error(options).argmin(1) == 1
    rotations[use_rest] = rest_rotations[use_rest]
    roots[use_rest] = rest_roots[use_rest]
    branches = np.eye(len(parents), dtype=bool)
    for j in reversed(order[1:]):
        branches[parents[j]] |= branches[j]
    # Try two-link limb segments before the short hubs that carry them.
    for degrees in ((-90, -45, 45, 90), (-30, -15, 15, 30)):
        swings = _swings(degrees)
        for joint in sorted(order[1:], key=lambda j: abs(branches[j].sum() - 4)):
            children = np.flatnonzero(parents == joint)
            if len(children) != 1:
                continue
            child = children[0]
            branch = branches[joint]
            distal = branches[child]
            translation = bind_translations(pivots, parents, rotations, roots)
            center = rotations[:, joint] @ pivots[joint] + translation[:, joint]

            relative = contribution(branch, center, translation)
            fixed = project(rotations, roots) - relative
            upper = swings
            lower = np.broadcast_to(np.eye(3), upper.shape)
            move = np.zeros_like(relative)
            if degrees[0] == -90 and np.count_nonzero(parents == child) == 1:
                # A bent chain can clear a silhouette gap that neither bone can cross alone.
                move = contribution(distal, rotations[:, child] @ pivots[child] + translation[:, child], translation)
                upper = np.concatenate([upper, np.repeat(swings[1:9], 4, axis=0)])
                lower = np.concatenate(
                    [lower, np.repeat(swings[1:9].reshape(2, 4, 3, 3), 4, axis=0).reshape(-1, 3, 3)]
                )
            candidates = fixed[:, None] + (relative - move)[:, None] @ upper.transpose(0, 2, 1)
            candidates += move[:, None] @ (upper @ lower).transpose(0, 2, 1)
            penalty = 0.005 * (np.arange(len(upper)) > 0) + 0.007 * np.square(upper - np.eye(3)).sum((1, 2)) / 8
            penalty += 0.003 * np.square(lower - np.eye(3)).sum((1, 2)) / 8
            best = _sequence(error(candidates) + penalty, np.concatenate((upper, lower), axis=1))
            rotations[:, distal] = lower[best, None] @ rotations[:, distal]
            rotations[:, branch] = upper[best, None] @ rotations[:, branch]
    return replace(initial, rotations=rotations, roots=roots)
