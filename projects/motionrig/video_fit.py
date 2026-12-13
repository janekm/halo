"""Refine a proposed rig and motion from the two visible filmstrip views."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .kinematics import compute_bone_transforms, compute_proximity_skinning_weights, topological_order
from .motion_skinning import bind_translations
from .part_fit import PartTracks
from .schema import BOX_SIZE, Z_MAX_VIEW, RigMotionPrediction
from .sections import center_chains


@dataclass
class Animation:
    pivots: np.ndarray
    indices: np.ndarray
    weights: np.ndarray
    rotations: np.ndarray
    roots: np.ndarray


def film_masks(image: Image.Image, frames: int) -> np.ndarray:
    """Recover foreground from the calibrated clay-render panels, ignoring the overlay."""
    pixels = np.asarray(image.convert("RGB"))
    size = pixels.shape[0] // 2
    if pixels.shape != (size * 2, frames * size, 3):
        raise ValueError("Expected two rows of square synchronized panels")
    panels = pixels.reshape(2, size, frames, size, 3).transpose(0, 2, 1, 3, 4)
    visible = panels[..., 0] < 228
    for color in ((205, 210, 220), (180, 190, 208), (210, 70, 70)):
        visible &= ~np.all(panels == color, axis=-1)
    visible[:, :, 4:21, 4:85] = False
    if not visible.any(axis=(0, 2, 3)).all():
        raise ValueError("Each frame needs at least one visible view")
    return visible


def initialize_animation(
    vertices: np.ndarray, prediction: RigMotionPrediction, *, section_faces: np.ndarray | None = None
) -> Animation:
    """Optionally center descending chains on rest sections, retaining the predicted swings."""
    order, valid = topological_order(prediction.parents)
    if not valid or prediction.motion is None or len(prediction.motion.keyframes) < 2:
        raise ValueError("Expected a rooted rig and at least two poses")
    rest = prediction.rest_positions
    pivots = rest if section_faces is None else center_chains(vertices, section_faces, rest, prediction.parents)
    indices, weights = compute_proximity_skinning_weights(
        vertices,
        pivots,
        prediction.parents,
        stiffness=np.array([joint.stiff for joint in prediction.joints]),
    )
    keyframes = prediction.keyframe_positions
    rotations = np.stack([compute_bone_transforms(rest, pose, prediction.parents)[0] for pose in keyframes])
    return Animation(pivots, indices, weights, rotations, keyframes[:, order[0]])


def _occupancy(points: torch.Tensor, size: int) -> torch.Tensor:
    """Bilinearly splat surface samples in both views with a one-pixel footprint."""
    uv = torch.stack((points[..., [0, 2]], points[..., [1, 2]])).flatten(0, 1)
    uv = torch.stack((uv[..., 0], Z_MAX_VIEW / BOX_SIZE - uv[..., 1]), dim=-1) * size - 0.5
    xy = uv.floor()
    x, y = (uv - xy).unbind(-1)
    offsets = torch.stack(((1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y), -1)
    indices = (xy[..., 1] * size + xy[..., 0]).long()
    indices = torch.stack((indices, indices + 1, indices + size, indices + size + 1), -1)
    inside = ((xy >= 0) & (xy < size - 1)).all(-1)
    density = points.new_zeros(len(uv), size * size)
    density.scatter_add_(1, indices.clamp(0, size * size - 1).flatten(1), (offsets * inside[..., None]).flatten(1))
    density = F.avg_pool2d(density.view(-1, 1, size, size), 3, stride=1, padding=1)
    return 1 - torch.exp(-density)


def shared_vertices(vertices, faces, motion):
    """Use one optimization variable per exact rest position without changing export topology.

    A UV or hard-normal seam often duplicates vertices across adjacent triangles.
    Separate weights would let these copies drift apart without changing edge lengths.
    """
    positions, first, remap = np.unique(vertices, axis=0, return_index=True, return_inverse=True)
    remap = remap.reshape(-1)
    compact = replace(motion, indices=motion.indices[first], weights=motion.weights[first])
    return positions, remap[faces], compact, remap


def refine_animation(
    vertices: np.ndarray,
    faces: np.ndarray,
    parents: np.ndarray,
    initial: Animation,
    film: Image.Image | None,
    *,
    device: str,
    fit_rig: bool = True,
    steps: int = 80,
    parts: PartTracks | None = None,
    part_weight: float = 4.0,
) -> Animation:
    """Optimize shared bind parameters and world-space rotations using only the input images."""
    order, valid = topological_order(parents)
    if not valid or steps < 1:
        raise ValueError("Expected a rooted tree and a positive step count")
    if fit_rig:
        vertices, faces, initial, remap = shared_vertices(vertices, faces, initial)
    else:
        remap = np.arange(len(vertices))
    if (film is None) == (parts is None) or not np.isfinite(part_weight) or part_weight < 0:
        raise ValueError("Provide either a film or part observations and a nonnegative weight")
    masks = film_masks(film, len(initial.roots)) if parts is None else parts.masks(len(faces), len(initial.roots))
    rng = np.random.default_rng(42)
    a, b, c = vertices[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if area.sum() <= 0:
        raise ValueError("Expected a nonempty surface")
    sample_faces = rng.choice(len(faces), size=4096, p=area / area.sum())
    triangles = faces[sample_faces]
    part_loss = parts.objective(sample_faces, device) if parts is not None and part_weight > 0 else None
    barycentric = rng.dirichlet([1, 1, 1], size=len(triangles))
    edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    # Every vertex can move independently when weights change. Sampling edges leaves
    # neighborhoods with no strain constraint and can tear the surface.

    def tensor(value):
        return torch.as_tensor(value, dtype=torch.float32, device=device)

    # A posed joint is the root plus the sum of rotated rest offsets on its ancestor path.
    paths = np.zeros((len(parents), len(parents)))
    for joint in order[1:]:
        paths[joint] = paths[parents[joint]]
        paths[joint, joint] = 1
    paths = tensor(paths)
    parent_ids = torch.as_tensor(parents.clip(min=0), device=device, dtype=torch.long)
    v = tensor(vertices / BOX_SIZE)
    face_ids = torch.as_tensor(triangles, device=device, dtype=torch.long)
    blend = tensor(barycentric)[None, :, :, None]
    edge_ids = torch.as_tensor(edges, device=device, dtype=torch.long)
    lengths = (v[edge_ids[:, 0]] - v[edge_ids[:, 1]]).norm(dim=-1)
    targets = tensor(masks).reshape(-1, 1, *masks.shape[-2:])
    active = targets.any(dim=(1, 2, 3))
    target = F.interpolate(targets[active], size=(80, 80), mode="area")
    target = F.max_pool2d(target, 3, stride=1, padding=1)
    base_rot = tensor(initial.rotations)
    base_root = tensor(initial.roots / BOX_SIZE)
    base_pivots = tensor(initial.pivots / BOX_SIZE)
    support = torch.as_tensor(initial.indices, device=device, dtype=torch.long)
    base_weights = tensor(initial.weights)
    logits = base_weights.clamp_min(1e-6).log()
    root_delta = torch.zeros_like(base_root, requires_grad=True)
    angle = torch.zeros_like(base_rot[..., 0], requires_grad=True)
    shift = torch.zeros_like(base_pivots, requires_grad=fit_rig)
    adjustment = torch.zeros_like(logits, requires_grad=fit_rig)
    optimizer = torch.optim.Adam(
        [
            {"params": [root_delta], "lr": 0.012},
            {"params": [angle], "lr": 0.055},
            {"params": [shift], "lr": 0.06},
            {"params": [adjustment], "lr": 0.12},
        ]
    )
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    for step in range(steps + 1):
        roots = base_root + root_delta
        pivots = base_pivots + 0.035 * shift.tanh()
        weights = (logits + adjustment).softmax(-1) if fit_rig else base_weights
        x, y, z = angle.unbind(-1)
        zero = torch.zeros_like(x)
        skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape_as(base_rot)
        rotation = torch.linalg.matrix_exp(skew) @ base_rot
        offsets = pivots - pivots[parent_ids]
        joints = roots[:, None] + paths @ (rotation[:, parent_ids] @ offsets[..., None]).squeeze(-1)
        translation = joints - (rotation @ pivots[..., None]).squeeze(-1)
        if step == steps:
            break

        transform = torch.cat([rotation, translation[..., None]], -1).flatten(2)
        dense = weights.new_zeros(len(v), len(parents)).scatter_add(1, support, weights)
        affine = (dense @ transform).reshape(len(rotation), len(v), 3, 4)
        surface = (affine[..., :3] @ v[..., None]).squeeze(-1) + affine[..., 3]
        samples = (surface[:, face_ids] * blend).sum(2)
        coverage = _occupancy(samples, 80)[active]
        silhouette = 0
        for scale in (1, 4, 10):
            pred = F.avg_pool2d(coverage, scale)
            observed = F.avg_pool2d(target, scale)
            intersection = (pred * observed).sum((1, 2, 3))
            silhouette += 1 - (2 * intersection / (pred + observed).sum((1, 2, 3)).clamp_min(1)).mean()

        posed_lengths = (surface[:, edge_ids[:, 0]] - surface[:, edge_ids[:, 1]]).norm(dim=-1)
        strain = ((posed_lengths - lengths) / lengths.clamp_min(0.001)).abs()
        regularizer = (
            0.40 * strain.mean()
            + 0.15 * angle.square().mean()
            + 0.10 * angle.diff(dim=0).square().mean()
            + 0.015 * adjustment.square().mean()
            + 0.02 * shift.square().mean()
            + 1.5 * root_delta.square().mean()
            + 2 * (-surface[..., 2].amin(1)).relu().mean()
        )
        loss = silhouette + regularizer
        if part_loss is not None:
            # Early attraction disambiguates limbs. Let silhouettes resolve finer alignment.
            loss = loss + part_weight * (1 - 0.9 * step / steps) * part_loss(samples)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        decay.step()
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite video fit")
    return Animation(
        pivots.detach().cpu().double().numpy() * BOX_SIZE,
        initial.indices[remap],
        weights.detach().cpu().double().numpy()[remap],
        rotation.detach().cpu().double().numpy(),
        roots.detach().cpu().double().numpy() * BOX_SIZE,
    )


def condition_skin(
    vertices,
    faces,
    parents,
    motion: Animation,
    *,
    device: str,
    steps: int = 120,
    translations: np.ndarray | None = None,
) -> Animation:
    """Minimize edge strain under the recovered motion, preserving trajectories and the rig.

    Each vertex has four candidate trajectories, one per joint. Optimizing a
    convex combination keeps one static skin for the entire clip. A positional
    tether avoids changing the action to make a rigid mesh look better.
    """
    vertices, faces, motion, remap = shared_vertices(vertices, faces, motion)
    edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=-1)
    height = float(np.ptp(vertices[:, 2]))
    if steps < 1 or height <= 0 or not np.any(lengths > 0):
        raise ValueError("Expected nonempty geometry and positive iterations")
    rotations = motion.rotations
    if translations is None:
        translations = bind_translations(motion.pivots, parents, rotations, motion.roots)
    tracks = np.einsum("fvkij,vj->fvki", rotations[:, motion.indices], vertices) + translations[:, motion.indices]
    tracks = torch.as_tensor(tracks / height, dtype=torch.float32, device=device)
    u, v = torch.as_tensor(edges, device=device, dtype=torch.long).T
    lengths = torch.as_tensor(lengths / height, device=device, dtype=torch.float32)
    prior = torch.as_tensor(motion.weights, device=device, dtype=torch.float32)
    target = (tracks * prior[..., None]).sum(2)
    logits = prior.clamp_min(1e-7).log().requires_grad_()
    optimizer = torch.optim.Adam([logits], lr=0.12)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    for _ in range(steps):
        weights = logits.softmax(-1)
        surface = (tracks * weights[..., None]).sum(2)
        residual = ((surface[:, u] - surface[:, v]).norm(dim=-1) - lengths) / lengths.clamp_min(0.001)
        # Pseudo-Huber downweights extreme outliers on tiny edges.
        loss = (residual.square() + 0.01**2).sqrt().mean()
        loss = loss + 25 * (surface - target).square().sum(-1).mean() + 0.01 * (weights - prior).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        decay.step()
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite weight fit")
    return replace(
        motion, indices=motion.indices[remap], weights=logits.detach().softmax(-1).cpu().double().numpy()[remap]
    )
