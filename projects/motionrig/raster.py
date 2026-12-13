"""Fast pure-NumPy orthographic mesh & skeleton renderer (silhouette, flat-shaded clay, normal, coordinate grid).

Requires ONLY NumPy and Pillow — runs cleanly in Halo's frozen Docker container with zero Blender/OpenGL/OpenCV!
Used both for:
  1. Exact deterministic orthographic silhouette IoU scoring (synthetic & real pi-H3 videos), and
  2. Ultra-fast multi-view VLM dataset image rendering (Front/Side/Back calibrated panels + motion filmstrips).
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .schema import BOX_SIZE, Z_MAX_VIEW, Z_MIN_VIEW, box_to_panel_uv


def _ortho_project_with_depth(vertices: np.ndarray, view: str, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (uv: (V, 2), depth: (V,)) where larger depth is CLOSER to the camera."""
    v = np.asarray(vertices, dtype=np.float64)
    uv = box_to_panel_uv(v, view, width, height)
    if view == "front":
        depth = v[:, 1]          # character faces +Y toward camera -> larger Y is closer
    elif view == "back":
        depth = -v[:, 1]
    elif view == "side":
        depth = v[:, 0]          # camera looks from +X toward -X -> larger X is closer
    else:
        raise ValueError(f"Unknown view: {view}")
    return uv, depth


def rasterize_orthographic(
    vertices: np.ndarray,
    faces: np.ndarray,
    view: str = "front",
    size: int = 256,
    shaded: bool = True,
    bg_rgb: tuple[int, int, int] = (238, 240, 244),
    base_rgb: tuple[int, int, int] = (178, 192, 212),
    *,
    side_from_negative_x: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized pure-NumPy scanline/bbox z-buffer rasterizer for orthographic views.

    Returns:
      rgb: (size, size, 3) uint8 image (if shaded=True, else binary mask broadcast)
      mask: (size, size) bool silhouette mask
    """
    V = np.asarray(vertices, dtype=np.float64)
    if view == "side" and side_from_negative_x:
        # A physical quarter turn keeps +Y to screen right with -X closest.
        # The frozen clay benchmark uses the opposite depth order.
        V = np.stack([V[:, 1], BOX_SIZE - V[:, 0], V[:, 2]], axis=1)
        view = "front"
    F = np.asarray(faces, dtype=np.int64)
    H = W = int(size)
    zbuf = np.full((H, W), -1e9, dtype=np.float32)
    mask = np.zeros((H, W), dtype=bool)
    rgb = np.empty((H, W, 3), dtype=np.uint8)
    rgb[:] = bg_rgb

    if len(F) == 0 or len(V) == 0:
        return rgb, mask

    uv, depth = _ortho_project_with_depth(V, view, W, H)

    # Precompute triangle 2D coordinates & face normals
    p0 = uv[F[:, 0]]
    p1 = uv[F[:, 1]]
    p2 = uv[F[:, 2]]
    z0 = depth[F[:, 0]]
    z1 = depth[F[:, 1]]
    z2 = depth[F[:, 2]]

    # Signed area in 2D (skip zero-area degenerate triangles)
    area = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
    keep = np.abs(area) > 1e-4
    if not np.any(keep):
        return rgb, mask

    F_k = F[keep]
    p0, p1, p2 = p0[keep], p1[keep], p2[keep]
    z0, z1, z2 = z0[keep], z1[keep], z2[keep]
    area = area[keep]

    # Per-face lighting (hemisphere + key + rim light so limbs/depth read cleanly!)
    if shaded:
        v0 = V[F_k[:, 0]]
        v1 = V[F_k[:, 1]]
        v2 = V[F_k[:, 2]]
        n = np.cross(v1 - v0, v2 - v0)
        n_len = np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        n = n / n_len
        # Flip normals facing away from camera so both sides of single-sided meshes shade cleanly
        cam_dir = np.array([0.0, 1.0, 0.0]) if view == "front" else (np.array([0.0, -1.0, 0.0]) if view == "back" else np.array([1.0, 0.0, 0.0]))
        flip = (n @ cam_dir) < 0
        n[flip] *= -1.0

        key_dir = cam_dir * 0.72 + np.array([0.35 if view != "side" else 0.0, 0.35 if view == "side" else 0.0, 0.60])
        key_dir /= np.linalg.norm(key_dir)
        fill_dir = np.array([-0.4, -0.3, 0.5])
        fill_dir /= np.linalg.norm(fill_dir)

        ndotl_key = np.clip(n @ key_dir, 0.0, 1.0)
        ndotl_fill = np.clip(n @ fill_dir, 0.0, 1.0)
        ndotv = np.clip(n @ cam_dir, 0.0, 1.0)
        rim = np.power(1.0 - ndotv, 2.2) * 0.22
        hemi = 0.25 + 0.12 * n[:, 2]
        lit = np.clip(hemi + 0.62 * ndotl_key + 0.18 * ndotl_fill + rim, 0.15, 1.15)
        # Subtle depth cue (nearer limbs slightly warmer/brighter to eliminate front/back ambiguity!)
        tri_z = (z0 + z1 + z2) / 3.0
        z_norm = np.clip((tri_z - 250.0) / 500.0, 0.0, 1.0)
        tint = np.stack([
            base_rgb[0] * (0.90 + 0.16 * z_norm),
            base_rgb[1] * (0.92 + 0.10 * z_norm),
            base_rgb[2] * (1.02 - 0.10 * z_norm),
        ], axis=1)
        tri_col = np.clip(tint * lit[:, None], 0, 255).astype(np.uint8)
    else:
        tri_col = None

    # Integer bounding boxes clipped to image
    x_min = np.maximum(np.floor(np.minimum(np.minimum(p0[:, 0], p1[:, 0]), p2[:, 0])).astype(np.int32), 0)
    x_max = np.minimum(np.ceil(np.maximum(np.maximum(p0[:, 0], p1[:, 0]), p2[:, 0])).astype(np.int32), W - 1)
    y_min = np.maximum(np.floor(np.minimum(np.minimum(p0[:, 1], p1[:, 1]), p2[:, 1])).astype(np.int32), 0)
    y_max = np.minimum(np.ceil(np.maximum(np.maximum(p0[:, 1], p1[:, 1]), p2[:, 1])).astype(np.int32), H - 1)

    valid = (x_min <= x_max) & (y_min <= y_max)
    # Process small triangles fast; for speed on high-poly meshes, vectorize per-triangle bbox
    idxs = np.nonzero(valid)[0]
    inv_area = 1.0 / area
    for i in idxs:
        x0i, x1i = int(x_min[i]), int(x_max[i])
        y0i, y1i = int(y_min[i]), int(y_max[i])
        xs = np.arange(x0i, x1i + 1, dtype=np.float64) + 0.5
        ys = np.arange(y0i, y1i + 1, dtype=np.float64) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        ia = inv_area[i]
        w0 = ((p1[i, 0] - gx) * (p2[i, 1] - gy) - (p2[i, 0] - gx) * (p1[i, 1] - gy)) * ia
        w1 = ((p2[i, 0] - gx) * (p0[i, 1] - gy) - (p0[i, 0] - gx) * (p2[i, 1] - gy)) * ia
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue
        zv = (w0 * z0[i] + w1 * z1[i] + w2 * z2[i]).astype(np.float32)
        sub_z = zbuf[y0i : y1i + 1, x0i : x1i + 1]
        closer = inside & (zv > sub_z)
        if not np.any(closer):
            continue
        sub_z[closer] = zv[closer]
        mask[y0i : y1i + 1, x0i : x1i + 1][closer] = True
        if shaded and tri_col is not None:
            rgb[y0i : y1i + 1, x0i : x1i + 1][closer] = tri_col[i]

    return rgb, mask


def draw_calibrated_panel(
    rgb: np.ndarray,
    view: str,
    joints_box: np.ndarray | None = None,
    parents: np.ndarray | None = None,
    title: str = "",
    draw_grid: bool = True,
) -> Image.Image:
    """Decorate an orthographic panel with the calibrated [0..1000] grid, Z=0 ground line, and optional skeleton."""
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    W, H = img.size

    if draw_grid:
        # Subtle 200-unit calibration grid
        for g in (200, 400, 500, 600, 800):
            x_px = int(round((g / BOX_SIZE) * W))
            col = (205, 210, 220) if g != 500 else (180, 190, 208)
            draw.line([(x_px, 0), (x_px, H - 1)], fill=col, width=1)
        for gz in (0, 200, 400, 600, 800):
            y_px = int(round((1.0 - (gz - Z_MIN_VIEW) / (Z_MAX_VIEW - Z_MIN_VIEW)) * H))
            if gz == 0:
                draw.line([(0, y_px), (W - 1, y_px)], fill=(210, 70, 70), width=2)
            else:
                draw.line([(0, y_px), (W - 1, y_px)], fill=(205, 210, 220), width=1)

    if joints_box is not None and len(joints_box) > 0:
        uv = box_to_panel_uv(joints_box, view, W, H)
        if parents is not None:
            for idx, par in enumerate(parents):
                if 0 <= par < len(uv) and par != idx:
                    draw.line(
                        [(float(uv[par, 0]), float(uv[par, 1])), (float(uv[idx, 0]), float(uv[idx, 1]))],
                        fill=(255, 110, 30),
                        width=2,
                    )
        for idx, (u, v) in enumerate(uv):
            r = 3 if (parents is not None and parents[idx] < 0) else 2
            col = (20, 140, 255) if (parents is not None and parents[idx] < 0) else (240, 45, 45)
            draw.ellipse([u - r, v - r, u + r, v + r], fill=col, outline=(255, 255, 255))

    if title:
        draw.rectangle([4, 4, min(W - 4, 4 + 7 * len(title) + 10), 20], fill=(25, 30, 40))
        draw.text((8, 6), title, fill=(245, 248, 252))
    return img


def make_rest_sheet(
    vertices: np.ndarray,
    faces: np.ndarray,
    panel_size: int = 256,
    *,
    side_from_negative_x: bool = False,
) -> Image.Image:
    """Create a 3-panel calibrated rest-pose sheet: [FRONT (X,Z) | SIDE (Y,Z) | BACK (-X,Z)]."""
    panels = []
    for view, label in (("front", "FRONT (X,Z)"), ("side", "SIDE (+Y,Z)"), ("back", "BACK (-X,Z)")):
        rgb, _ = rasterize_orthographic(
            vertices, faces, view=view, size=panel_size, shaded=True, side_from_negative_x=side_from_negative_x
        )
        panels.append(draw_calibrated_panel(rgb, view=view, title=label, draw_grid=True))
    sheet = Image.new("RGB", (panel_size * 3, panel_size), (238, 240, 244))
    for i, p in enumerate(panels):
        sheet.paste(p, (i * panel_size, 0))
    return sheet


def make_motion_filmstrip(
    posed_vertices_seq: list[np.ndarray],
    faces: np.ndarray,
    timestamps: list[float],
    panel_size: int = 192,
    *,
    side_from_negative_x: bool = False,
) -> Image.Image:
    """Create a 2-row synchronized filmstrip: top row = FRONT (X,Z) keyframes, bottom row = SIDE (+Y,Z)."""
    K = len(posed_vertices_seq)
    sheet = Image.new("RGB", (panel_size * K, panel_size * 2), (238, 240, 244))
    for k, (verts, tv) in enumerate(zip(posed_vertices_seq, timestamps, strict=True)):
        for row, view in enumerate(("front", "side")):
            rgb, _ = rasterize_orthographic(
                verts, faces, view=view, size=panel_size, shaded=True, side_from_negative_x=side_from_negative_x
            )
            panel = draw_calibrated_panel(rgb, view=view, title=f"{view[0].upper()} t={tv:.2f}", draw_grid=True)
            sheet.paste(panel, (k * panel_size, row * panel_size))
    return sheet


def silhouette_iou(mask_pred: np.ndarray, mask_gt: np.ndarray) -> float:
    """Exact binary mask Intersection-over-Union."""
    a = np.asarray(mask_pred, dtype=bool)
    b = np.asarray(mask_gt, dtype=bool)
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 1.0
    inter = int(np.logical_and(a, b).sum())
    return float(inter / union)
