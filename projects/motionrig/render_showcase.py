"""Render Before/After comparison strips & export skinned animated .glb files for MotionRig showcase.

Produces:
  1. Animated glTF 2.0 (.glb) assets for Base vs. Stage-1 SFT vs. Stage-2 SMPO vs. Target
     (loadable directly in the user's SwiftUI/Metal Review App and our Three.js Lovable showcase!)
  2. Crisp PNG visual comparison filmstrips (FRONT | SIDE clay mesh + predicted 3D skeleton + metrics)
     suitable for SUBMISSION.md and the interactive competition writeup.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from datasets import load_from_disk
from PIL import Image, ImageDraw

from projects.motionrig.export_glb import export_prediction_to_glb
from projects.motionrig.kinematics import (
    compute_bone_transforms,
    compute_proximity_skinning_weights,
    skin_vertices_lbs,
)
from projects.motionrig.raster import draw_calibrated_panel, rasterize_orthographic
from projects.motionrig.schema import parse_prediction


def _render_pred_strip(
    verts: np.ndarray,
    faces: np.ndarray,
    raw_json: str,
    label: str,
    score: float,
    panel_size: int = 160,
) -> Image.Image:
    pred = parse_prediction(raw_json)
    n_cols = 6
    canvas = Image.new("RGB", (panel_size * n_cols, panel_size * 2 + 24), (24, 28, 36))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 5), f"{label}  |  Composite: {score:.1f}", fill=(240, 244, 250))

    if pred.parse_error is not None or not pred.joints:
        draw.text((16, panel_size), f"PARSE ERROR: {pred.parse_error}", fill=(255, 110, 110))
        return canvas

    rest_j = pred.rest_positions
    parents = pred.parents
    stiff = np.array([j.stiff for j in pred.joints], dtype=np.float64)
    skin_idx, skin_w = compute_proximity_skinning_weights(verts, rest_j, parents, stiffness=stiff, top_k=4)

    kfs = pred.motion.keyframes if (pred.motion is not None and pred.motion.keyframes) else None
    for k in range(n_cols):
        if kfs is not None:
            pose_j = kfs[min(k, len(kfs) - 1)].pos
            R, t = compute_bone_transforms(rest_j, pose_j, parents)
            pv = skin_vertices_lbs(verts, skin_idx, skin_w, R, t)
        else:
            pose_j = rest_j
            pv = verts
        rgb_f, _ = rasterize_orthographic(pv, faces, view="front", size=panel_size, shaded=True)
        rgb_s, _ = rasterize_orthographic(pv, faces, view="side", size=panel_size, shaded=True)
        pf = draw_calibrated_panel(rgb_f, "front", joints_box=pose_j, parents=parents, title=f"F{k}")
        ps = draw_calibrated_panel(rgb_s, "side", joints_box=pose_j, parents=parents, title=f"S{k}")
        canvas.paste(pf, (k * panel_size, 24))
        canvas.paste(ps, (k * panel_size, 24 + panel_size))
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Before/After MotionRig comparison PNGs and animated GLBs.")
    ap.add_argument("--dataset", required=True, help="Local Arrow dataset dir (test split or pi-H3 test)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--preds", nargs="+", required=True, help="Pairs of label=path_to_preds.jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-items", type=int, default=8)
    ap.add_argument("--task-filter", default=None, help="Optional task_type filter (e.g. text_to_rig_anim)")
    args = ap.parse_args()

    ds = load_from_disk(args.dataset)
    if hasattr(ds, "keys") and args.split in ds:
        ds = ds[args.split]

    models: list[tuple[str, dict[str, dict[str, Any]]]] = []
    for spec in args.preds:
        label, p = spec.split("=", 1)
        by_id = {json.loads(l)["id"]: json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()}
        models.append((label, by_id))

    out_dir = Path(args.out_dir)
    glb_dir = out_dir / "glbs"
    png_dir = out_dir / "comparisons"
    glb_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)

    # Rank rows by largest gain between last model (best) and first model (base)
    candidates = []
    for i in range(len(ds)):
        row = ds[i]
        if args.task_filter and row.get("task_type") != args.task_filter:
            continue
        rid = str(row.get("id", str(i)))
        if not all(rid in m_map for _, m_map in models):
            continue
        base_s = float(models[0][1][rid].get("composite_score", 0.0))
        best_s = float(models[-1][1][rid].get("composite_score", 0.0))
        candidates.append((best_s - base_s, best_s, i, rid))

    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    picked = candidates[: args.max_items]
    manifest: list[dict[str, Any]] = []

    for delta, best_s, idx, rid in picked:
        row = ds[idx]
        meta = json.loads(row["eval_meta"]) if isinstance(row.get("eval_meta"), str) else row["eval_meta"]
        verts = np.asarray(meta["vertices"], dtype=np.float64)
        faces = np.asarray(meta["faces"], dtype=np.int64)
        safe_id = rid.replace("/", "_")[:60]

        strips = []
        glb_paths: dict[str, str] = {}
        scores: dict[str, float] = {}
        for label, m_map in models:
            rec = m_map[rid]
            sc = float(rec.get("composite_score", 0.0))
            scores[label] = round(sc, 2)
            strips.append(_render_pred_strip(verts, faces, rec["raw_output"], label, sc))
            pred = parse_prediction(rec["raw_output"])
            if pred.parse_error is None and pred.joints:
                gp = glb_dir / f"{safe_id}__{label.lower().replace(' ', '_')}.glb"
                export_prediction_to_glb(verts, faces, pred, gp, fps=24, clip_name=f"{label}_{row.get('task_type','')}")
                glb_paths[label] = str(gp)

        total_h = sum(s.height for s in strips) + 6 * (len(strips) - 1)
        comb = Image.new("RGB", (strips[0].width, total_h), (16, 18, 24))
        y = 0
        for s in strips:
            comb.paste(s, (0, y))
            y += s.height + 6
        comp_path = png_dir / f"{safe_id}_compare.png"
        comb.save(comp_path, format="PNG", optimize=True)

        manifest.append({
            "id": rid,
            "task_type": row.get("task_type"),
            "caption": row.get("caption"),
            "scores": scores,
            "delta": round(delta, 2),
            "compare_png": str(comp_path),
            "glbs": glb_paths,
        })

    (out_dir / "showcase_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Exported {len(manifest)} showcase comparisons & GLBs to {out_dir}")


if __name__ == "__main__":
    main()
