"""Optional limb observations for calibrated, colour-coded front and side videos."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .schema import BOX_SIZE, Z_MAX_VIEW


def decode_parts(panels: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Decode saturated material colours, reserving -2 for background and -1 for unmarked skin."""
    if panels.ndim != 5 or panels.shape[0] != 2 or panels.shape[-1] != 3 or panels.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB panels [2, frames, height, width, 3]")
    if palette.ndim != 2 or palette.shape[1] != 3 or not 1 <= len(palette) <= 32 or palette.dtype != np.uint8:
        raise ValueError("Expected one to 32 RGB colours")

    def chroma(rgb):
        delta = rgb - rgb.mean(-1, keepdims=True)
        return delta / np.maximum(np.linalg.norm(delta, axis=-1, keepdims=True), 1)

    keys = chroma(palette.astype(np.float32))
    if np.any(np.ptp(palette, axis=1) < 60) or np.any(np.triu(keys @ keys.T, k=1) > 0.92):
        raise ValueError("Part colours must have distinct saturated hues")
    rgb = panels.astype(np.float32)
    background = np.median(rgb[:, :, :4], axis=(2, 3), keepdims=True)
    foreground = np.linalg.norm(rgb - background, axis=-1) > 32
    score = chroma(rgb) @ keys.T
    marked = (np.ptp(rgb, axis=-1) > 62) & (score.max(-1) > 0.957)
    return np.where(foreground, np.where(marked, score.argmax(-1), -1), -2).astype(np.int16)


@dataclass
class PartTracks:
    """Each face has one fixed part ID or -1. Pixels additionally allow -2 for background."""

    face_parts: np.ndarray
    labels: np.ndarray

    def masks(self, faces: int, frames: int) -> np.ndarray:
        if (
            faces < 1
            or self.face_parts.shape != (faces,)
            or self.face_parts.dtype.kind != "i"
            or self.face_parts.min() < -1
        ):
            raise ValueError("Expected one signed part ID per triangle")
        labels = self.labels
        if (
            not labels.size
            or labels.ndim != 4
            or labels.shape[:2] != (2, frames)
            or labels.shape[2] != labels.shape[3]
            or labels.dtype.kind != "i"
            or labels.min() < -2
            or labels.max() > self.face_parts.max()
            or self.face_parts.max() >= 32
        ):
            raise ValueError("Expected matching front and side label panels")
        if np.any(~np.isin(np.unique(labels[labels >= 0]), self.face_parts)):
            raise ValueError("A visible material has no matching triangle")
        foreground = labels != -2
        if not foreground.any(axis=(0, 2, 3)).all():
            raise ValueError("Each frame needs at least one visible view")
        return foreground

    def objective(self, sample_faces: np.ndarray, device: str):
        """Match material centres and extents. Weak/occluded views contribute less.

        A silhouette gradient vanishes when projected regions do not overlap. Moments
        still give a direction to move. We weight by the visible fraction relative
        to the largest observation, and bound the influence of inconsistent heights.
        """
        parts = np.unique(self.face_parts[self.face_parts >= 0])
        membership = self.face_parts[sample_faces][None, :] == parts[:, None]
        usable = membership.sum(1) >= 4
        if not np.any(usable):
            raise ValueError("No marked triangle region has enough samples")
        membership = membership[usable]
        basis = torch.as_tensor(membership / membership.sum(1, keepdims=True), device=device, dtype=torch.float32)
        size = self.labels.shape[-1]
        targets = []
        counts = []
        for part in parts[usable]:
            mask = self.labels == part
            hist = np.stack([mask.sum(-2), mask.sum(-1)], -2)
            count = mask.sum((-1, -2))
            coords = (np.arange(size) + 0.5) / size
            weights = hist / np.maximum(count[..., None, None], 1)
            mean = weights @ coords
            deviation = np.sqrt(np.maximum(weights @ coords**2 - mean**2, 0))
            targets.append(np.concatenate([mean, deviation], axis=-1))
            counts.append(count)
        target = np.stack(targets, axis=2)
        count = np.stack(counts, axis=2)
        confidence = count / np.maximum(count.max(axis=(0, 1)), 1)
        confidence[count < max(6, size * size * 0.00035)] = 0
        mismatch = np.abs(target[0, ..., 1] - target[1, ..., 1])
        both = (confidence > 0.2).all(axis=0)
        confidence[:, both] *= np.minimum(1, 0.06 / np.maximum(mismatch[both], 1e-6))
        reliability = torch.as_tensor(confidence, dtype=torch.float32, device=device)
        observed = torch.as_tensor(target, dtype=torch.float32, device=device)

        def loss(points: torch.Tensor) -> torch.Tensor:
            centre = basis @ points
            spread = ((basis @ points.square()) - centre.square()).clamp_min(1e-7).sqrt()
            projected = torch.stack(
                [
                    torch.stack(
                        [centre[..., axis], Z_MAX_VIEW / BOX_SIZE - centre[..., 2], spread[..., axis], spread[..., 2]],
                        -1,
                    )
                    for axis in (0, 1)
                ]
            )
            error = ((projected - observed).square() + 0.005**2).sqrt() - 0.005
            distance = error[..., :2].sum(-1) + 0.6 * error[..., 2:].sum(-1)
            return (distance * reliability).sum() / reliability.sum().clamp_min(1)

        return loss
