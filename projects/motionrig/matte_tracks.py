"""Track unpainted matte surfaces with two calibrated orthographic views.

Only an 8-bit greyscale image leaves the target renderer. Depth used to
initialize tracks is rasterized separately from the supplied rest mesh.
"""

from __future__ import annotations

import cv2
import numpy as np

from .schema import BOX_SIZE, Z_MAX_VIEW
from .view_tracks import codec, raster


def render(x, faces, poses, *, size=256, zoom=.68, key=(-.42, .63, .66)):
    """Flat Lambertian shading, constant material and light. No point or part colours."""
    center, _, lens, shift = codec(x, zoom)
    light = np.array(key, dtype=float)
    if light.shape != (3,) or not np.isfinite(light).all() or np.linalg.norm(light) < 1.e-10:
        raise ValueError("Expected a nonzero light direction")
    light /= np.linalg.norm(light)
    images = []
    for points in poses:
        view = (points - center) * lens + shift
        a, b, c = view[faces].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        normal /= np.maximum(1.e-9, np.linalg.norm(normal, axis=1, keepdims=True))
        pair = []
        for side in (False, True):
            n = np.stack([normal[:, 1], -normal[:, 0], normal[:, 2]], 1) if side else normal
            facing = np.where(n[:, 1:2] < 0, -n, n)
            gray = np.rint(84 + 156 * np.maximum(0., facing @ light)).astype(np.uint8)
            image = raster(view, faces, gray[:, None], side, size, interpolate=False)
            pair.append(cv2.GaussianBlur(image[:, :, 0], (3, 3), .65))
        images.append(pair)
    return np.ascontiguousarray(images).transpose(1, 0, 2, 3)


def visible(x, faces, m, side, size, zoom):
    """Project visible rest points. The moving character contributes no depth or IDs."""
    center, _, lens, shift = codec(x, zoom)
    view = (x - center) * lens + shift
    return _project(view, faces, m, side, size)


def _project(view, faces, m, side, size):
    horizontal, depth = (view[:, 1], -view[:, 0]) if side else (view[:, 0], view[:, 1])
    uv = np.stack([horizontal[m], Z_MAX_VIEW - view[m, 2]], axis=1) * (size / BOX_SIZE) - .5
    distance = 12 + (depth - depth.min()) * 230. / max(1., np.ptp(depth))
    frame = raster(view, faces, distance[:, None], side, size, interpolate=True)[:, :, 0]
    index = np.floor(uv).astype(int)
    offsets = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    i, j = (index[:, None] + offsets).clip(0, size - 1).transpose(2, 0, 1)
    adjacent = frame[j, i]
    valid = np.any(np.abs(adjacent - distance[m, None]) <= 5.5, axis=1)
    return uv.astype("f"), valid


def follow(source, sequence, start, *, window=13):
    """Track from rest one frame at a time. Reject drift using reverse tracking."""
    opts = {
        "winSize": (window, window), "maxLevel": 3,
        "criteria": (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 15, .02),
    }
    points = start.copy()
    quality = np.ones(len(points))
    for frame in sequence:
        moved, ok, mae = cv2.calcOpticalFlowPyrLK(source, frame, points, None, **opts)
        back, back_ok, _ = cv2.calcOpticalFlowPyrLK(frame, source, moved, None, **opts)
        valid = (ok[:, 0] > 0) & (back_ok[:, 0] > 0) & np.isfinite(moved).all(1) & np.isfinite(back).all(1)
        # The image library leaves error values undefined for unsuccessful tracks.
        penalty = np.full(len(points), np.inf)
        cycle = np.linalg.norm(back[valid] - points[valid], axis=1)
        penalty[valid] = (cycle / .95)**2 + (mae[valid, 0] / 20.)**2
        quality = np.minimum(quality, 1. / (1. + penalty))
        points[valid] = moved[valid]
        source = frame
    return points - start, quality


def track(x, faces, m, images, *, zoom=.68, window=13):
    """Return endpoint measurements and per-axis confidence for each independent motion."""
    if (
        images.ndim != 5 or images.shape[0] != 2 or images.shape[3] != images.shape[4]
        or images.dtype != np.uint8 or min(images.shape[1:3]) < 1 or len(m) < 1 or window < 3
    ):
        raise ValueError("Expected [2, motions, frames, size, size] greyscale clips")
    size = images.shape[-1]
    source = render(x, faces, x[None], size=size, zoom=zoom)[:, 0]
    factor = np.ptp(x, axis=0).max() / (zoom * size)
    weighted = np.zeros((images.shape[1], len(m), 3))
    confidence = np.zeros_like(weighted)
    for side in range(2):
        start, keep = visible(x, faces, m, side, size, zoom)
        if not keep.any():
            continue
        for i, seq in enumerate(images[side]):
            flow, q = follow(source[side], seq, start[keep], window=window)
            for channel, axis in enumerate((side, 2)):
                weighted[i, keep, axis] += factor * flow[:, channel] * q * (1 if channel == 0 else -1)
                confidence[i, keep, axis] += q
    points = x[m] + weighted / np.maximum(confidence, 1.e-8)
    return points, confidence.clip(0., 1.)


def align(x, faces, m, images, proposed, *, zoom=.68, window=11):
    """Compare predicted endpoint renders to the unpainted target images.

    Reopening tracks on the posed prediction recovers points that were hidden
    at rest. All visibility masks here come from the prediction itself.
    """
    if images.ndim != 4 or images.shape[1] != len(proposed) or images.shape[0] != 2:
        raise ValueError("Expected paired endpoint frames")
    size = images.shape[-1]
    center, _, lens, shift = codec(x, zoom)
    rendered = render(x, faces, proposed, size=size, zoom=zoom)
    factor = BOX_SIZE / (lens * size)
    weighted = np.zeros((len(proposed), len(m), 3))
    confidence = np.zeros_like(weighted)
    for i, points in enumerate(proposed):
        view = (points - center) * lens + shift
        for side in range(2):
            start, keep = _project(view, faces, m, side, size)
            if not keep.any():
                continue
            flow, q = follow(rendered[side, i], [images[side, i]], start[keep], window=window)
            for channel, axis in enumerate((side, 2)):
                weighted[i, keep, axis] += factor * flow[:, channel] * q * (1 if channel == 0 else -1)
                confidence[i, keep, axis] += q
    target = proposed[:, m] + weighted / np.maximum(confidence, 1.e-8)
    return target, confidence.clip(0., 1.)
