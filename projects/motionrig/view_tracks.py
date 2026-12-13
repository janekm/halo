"""Decode 2D tracks from calibrated renders of a normalized rest-coordinate texture.

This synthetic material records which *rest* point is visible in each pixel.
Both cameras are orthographic. Neither camera conveys depth in the posed frame.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .schema import BOX_SIZE, Z_MAX_VIEW


def raster(vertices, faces, colors, side, size, *, interpolate):
    """Closest opaque triangle per pixel. Both cameras see the same upwards axis."""
    x, y, z = vertices.T
    screen, depth = (y, -x) if side else (x, y)
    uv = np.stack([screen, Z_MAX_VIEW - z], axis=1) * (size / BOX_SIZE)
    out = np.zeros((size * size, 3), dtype=np.uint8)
    if not interpolate:
        out[:] = (28, 32, 41)
    zbuf = np.full(size * size, -np.inf)
    for start in range(0, len(faces), 1024):
        triangles = faces[start : start + 1024]
        points = uv[triangles]
        low = np.floor(points.min(1)).astype(int).clip(0, size)
        high = np.ceil(points.max(1)).astype(int).clip(0, size)
        width, height = (high - low).T
        lengths = width * height
        row = np.repeat(np.arange(len(triangles)), lengths)
        offset = np.arange(len(row)) - (np.cumsum(lengths) - lengths)[row]
        u = low[row, 0] + offset % width[row]
        v = low[row, 1] + offset // width[row]
        a, b, c = points[row].transpose(1, 2, 0)
        bx, by = b - a
        cx, cy = c - a
        dx, dy = u + 0.5 - a[0], v + 0.5 - a[1]
        det = bx * cy - by * cx
        valid = np.abs(det) > 1e-8
        det = np.where(valid, det, 1.0)
        r = (dx * cy - dy * cx) / det
        s = (bx * dy - by * dx) / det
        mask = valid & (r >= 0) & (s >= 0) & (r + s <= 1)
        pixel = (v * size + u)[mask]
        weights = np.stack([1 - r - s, r, s], axis=1)[mask]
        index = row[mask]
        distance = (weights * depth[triangles[index]]).sum(1)
        np.maximum.at(zbuf, pixel, distance)
        keep = distance == zbuf[pixel]
        if interpolate:
            visible = triangles[index[keep]]
            rgb = (weights[keep, :, None] * colors[visible]).sum(1)
            out[pixel[keep]] = np.rint(rgb).astype(np.uint8)
        else:
            out[pixel[keep]] = colors[start + index[keep]]
    return out.reshape(size, size, 3)


def codec(x, zoom):
    """Use one isotropic rest-space scale for all three channels."""
    size = np.ptp(x, axis=0).max()
    center = (x.min(0) + x.max(0)) * 0.5
    if size <= 0 or not np.isfinite(size) or zoom <= 0:
        raise ValueError("Expected nondegenerate rest coordinates and positive zoom")
    rgb = (x - center) * (250.0 / size) + 128
    lens = zoom * BOX_SIZE / size
    shift = np.array([BOX_SIZE * 0.5, BOX_SIZE * 0.5, Z_MAX_VIEW - BOX_SIZE * 0.5])
    return center, rgb, lens, shift


def render(x, f, t, *, size=320, zoom=0.62):
    """Interpolate a material coordinate pass before 8-bit quantization, with no depth output."""
    center, rgb, lens, shift = codec(x, zoom)
    view = (t - center) * lens + shift
    return np.stack([[raster(v, f, rgb, s, size, interpolate=True) for v in view] for s in (False, True)])


def decode(x, m, panels, *, knn=10, th=4.4, zoom=0.62):
    """Estimate projected coordinates and confidence from visible pixels only.

    Markers are addressed by their rest positions. A first-order local
    interpolation recovers subpixel positions without requesting a triangle ID
    or visibility buffer. Zero confidence coordinates are placeholders.
    """
    if (
        panels.ndim != 5
        or panels.shape[0] != 2
        or panels.shape[-1] != 3
        or panels.shape[2] != panels.shape[3]
        or panels.dtype != np.uint8
        or not len(m)
        or knn < 4
        or th <= 0
        or zoom <= 0
    ):
        raise ValueError("Expected a front and side pair of square byte films")
    # Fit an affine map from local 3D rest colour to image position in each view.
    center, rgb, lens, shift = codec(x, zoom)
    targets = rgb[m]
    extent = np.ptp(x, axis=0).max()
    cam = panels.shape[-2]
    M = len(targets)
    T = len(panels[0])
    positions = np.zeros((2, T, M, 2))
    confidence = np.zeros((2, T, M))
    for s in range(2):
        for i in range(T):
            img = panels[s, i]
            iy, ix = np.where(img[:, :, 0] > 0)
            if len(ix) < knn:
                continue
            colors = img[iy, ix].astype(float)
            uv = np.stack([ix + 0.5, cam - iy - 0.5], axis=-1)
            # Quantization often gives many pixels the same RGB distance.
            # Resolve ties in scan order, independently of the SciPy version.
            # The added squared distance is below 1e-6. The fit uses RGB only.
            rank = 1e-3 * np.sqrt(np.arange(len(colors)) / len(colors))
            tree = cKDTree(np.column_stack([colors, rank]))
            _, indices = tree.query(np.column_stack([targets, np.zeros(M)]), k=knn)
            dist = np.linalg.norm(colors[indices] - targets[:, None], axis=2)
            # Nearby folds can project far apart. Fit only to one local sheet.
            screen = uv[indices]
            delta = screen - screen[:, :1]
            w = np.exp(-0.5 * ((dist / (th * 0.72)) ** 2 + (np.linalg.norm(delta, axis=-1) / (th * 0.65)) ** 2))
            w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
            A = np.concatenate([colors[indices] - targets[:, None], np.ones((M, knn, 1))], axis=-1)
            AtW = A.swapaxes(1, 2) * w[:, None, :]
            N = AtW @ A + np.diag([0.3, 0.3, 0.3, 0.0001])
            B = np.linalg.solve(N, AtW @ delta)
            residual = np.linalg.norm(A @ B - delta, axis=-1)
            rms = np.sqrt((w * residual**2).sum(1))
            uv = screen[:, 0] + B[:, -1]
            pos = (uv / cam - 0.5) * BOX_SIZE / lens + center[[s, 2]]
            visibility = np.exp(-0.5 * ((dist[:, 0] / (th * 0.47)) ** 2 + (rms / 0.85) ** 2))
            visibility[dist[:, 0] > th] = 0.0
            positions[s, i] = pos
            confidence[s, i] = visibility
    # Stereo consistency protects the common coordinate.
    a, b = confidence
    gap = np.abs(positions[0, :, :, 1] - positions[1, :, :, 1]) / extent
    atten = np.where((a > 0.15) & (b > 0.15), np.minimum(1.0, 0.012 / np.maximum(1.0e-6, gap)), 1.0)
    heights = np.sum(positions[..., 1] * confidence, axis=0) / np.maximum(1e-8, confidence.sum(0))
    signal = np.stack([positions[0, :, :, 0], positions[1, :, :, 0], heights], axis=-1)
    quality = np.stack([a, b, np.maximum(a, b)], axis=-1) * atten[..., None]
    signal = np.where(quality > 0, signal, x[m])
    return signal, quality
