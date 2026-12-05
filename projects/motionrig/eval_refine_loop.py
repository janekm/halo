"""Closed-loop 1-step visual self-refinement evaluator for MotionRig.

Runs on Pass-1 predictions (from `eval_motionrig.py --save-preds`):
  1. Parses Pass-1 rig+motion and computes exact 3D physics diagnostics (NO ground-truth leakage!
     Uses ONLY self-contained 3D mesh/physics/video-mask diagnostics available at test time!).
  2. When Pass-1 exhibits a physics defect (floor penetration, bone stretching, foot slide,
     inverted hinge, self-collision, low silhouette match on video, or invalid tree), renders
     the deformed midpoint pose (FRONT | SIDE clay + skeleton overlay) with `raster.py`.
  3. Prompts the SAME model (`Task: visual_refine`) with Image 1 (rest sheet), Image 2
     (rendered flawed pose), the test-time diagnostic string, and Pass-1 JSON.
  4. Evaluates Pass-2 output with the exact same `verify_prediction` and reports Pass-1 vs Pass-2 deltas.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from projects.motionrig.eval_motionrig import (
    _decode_mask_b64,
    _extract_images_and_text,
    _generate_batch,
    _load_eval_rows,
    _load_model_and_processor,
)
from projects.motionrig.kinematics import (
    compute_bone_transforms,
    compute_proximity_skinning_weights,
    skin_vertices_lbs,
)
from projects.motionrig.raster import draw_calibrated_panel, rasterize_orthographic
from projects.motionrig.schema import REST_HEIGHT, SYSTEM_PROMPT, parse_prediction, serialize_prediction
from projects.motionrig.verifier import VerificationResult, verify_prediction


def _test_time_diagnostic(vr: VerificationResult, task_type: str) -> tuple[bool, str]:
    """Build an honest test-time-only diagnostic string (uses ZERO ground-truth joints/keyframes!)."""
    issues: list[str] = []
    if not vr.valid_json:
        return False, ""
    if not vr.valid_tree:
        issues.append("Skeleton hierarchy is not a valid single-root tree (check parent indices).")
    if vr.bone_length_drift is not None and vr.bone_length_drift > 0.03:
        issues.append(f"Bone length drift is {vr.bone_length_drift * 100:.1f}% across keyframes (keep bones rigid).")
    if vr.floor_penetration_share is not None and vr.floor_penetration_share > 0.01:
        issues.append(f"Mesh/joints penetrate below Z=0 ground plane ({vr.floor_penetration_share * 100:.1f}% of samples).")
    if vr.contact_slide_share is not None and vr.contact_slide_share > 0.04:
        issues.append(f"Planted contact feet slide horizontally by {vr.contact_slide_share * 100:.1f}% of character height.")
    if vr.hinge_validity is not None and vr.hinge_validity < 0.85:
        issues.append("Detected inverted or hyper-extended hinge angle on knee/elbow joints.")
    if vr.self_collision_rate is not None and vr.self_collision_rate > 0.08:
        issues.append(f"Detected limb self-collision ({vr.self_collision_rate * 100:.1f}% of bone pairs).")
    if vr.joint_interiority is not None and vr.joint_interiority < 0.80:
        issues.append(f"Several rest joints sit outside the character mesh silhouette (interiority {vr.joint_interiority * 100:.0f}%).")
    if vr.silhouette_iou_mean is not None and vr.silhouette_iou_mean < 0.72:
        issues.append(f"Skinned mesh silhouette IoU with dual-view video is low ({vr.silhouette_iou_mean:.2f}); align limb positions to Front and Side views.")
    if vr.motion_energy is not None and vr.motion_energy < 0.025 and task_type != "static_rig":
        issues.append("Predicted motion is nearly static; increase limb articulation to match the requested action.")
    if not issues:
        return False, ""
    return True, " ".join(issues[:3])


def _render_candidate_midpoint(
    verts: np.ndarray,
    faces: np.ndarray,
    pred: Any,
    panel_size: int = 224,
) -> Image.Image:
    rest_j = pred.rest_positions
    parents = pred.parents
    stiff = np.array([j.stiff for j in pred.joints], dtype=np.float64)
    if pred.motion is not None and pred.motion.keyframes:
        mid_k = len(pred.motion.keyframes) // 2
        pose_j = pred.motion.keyframes[mid_k].pos
        skin_idx, skin_w = compute_proximity_skinning_weights(verts, rest_j, parents, stiffness=stiff, top_k=4)
        R, t = compute_bone_transforms(rest_j, pose_j, parents)
        pv = skin_vertices_lbs(verts, skin_idx, skin_w, R, t)
    else:
        pose_j = rest_j
        pv = verts
    rgb_f, _ = rasterize_orthographic(pv, faces, view="front", size=panel_size, shaded=True)
    rgb_s, _ = rasterize_orthographic(pv, faces, view="side", size=panel_size, shaded=True)
    pf = draw_calibrated_panel(rgb_f, "front", joints_box=pose_j, parents=parents, title="CANDIDATE FRONT")
    ps = draw_calibrated_panel(rgb_s, "side", joints_box=pose_j, parents=parents, title="CANDIDATE SIDE")
    sheet = Image.new("RGB", (panel_size * 2, panel_size), (238, 240, 244))
    sheet.paste(pf, (0, 0))
    sheet.paste(ps, (panel_size, 0))
    return sheet


def main() -> None:
    ap = argparse.ArgumentParser(description="Closed-loop 1-step visual self-refinement evaluator for MotionRig.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--revision", default="1297fd7dfeac4598948a5d15886968435c81c2b7")
    ap.add_argument("--chat-template", default="jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--pass1-preds", required=True, help="JSONL file written by eval_motionrig.py --save-preds")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--max-new-tokens", type=int, default=2600)
    ap.add_argument("--temperature", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-preds", default=None)
    args = ap.parse_args()

    t0 = time.time()
    rows = _load_eval_rows(args.dataset, args.split, max_samples=None)
    pass1_by_id = {
        json.loads(line)["id"]: json.loads(line)
        for line in Path(args.pass1_preds).read_text().splitlines()
        if line.strip()
    }

    # Evaluate Pass-1 and identify rows eligible for honest test-time visual refinement
    pass1_results: list[dict[str, Any]] = []
    refine_queue: list[tuple[int, list[Image.Image], str, str]] = []

    for idx, row in enumerate(rows):
        rid = str(row.get("id", str(idx)))
        task = str(row.get("task_type", "video_to_rig_anim"))
        if task == "visual_refine":
            # Skip synthetic visual_refine rows; closed-loop refinement operates on Pass-1 generated predictions!
            continue
        p1_rec = pass1_by_id.get(rid)
        if p1_rec is None:
            continue
        meta = json.loads(row["eval_meta"]) if isinstance(row.get("eval_meta"), str) else (row.get("eval_meta") or {})
        verts = np.asarray(meta["vertices"], dtype=np.float64) if meta.get("vertices") is not None else None
        faces = np.asarray(meta["faces"], dtype=np.int64) if meta.get("faces") is not None else None
        gt_joints = np.asarray(meta["gt_rest_joints"], dtype=np.float64) if meta.get("gt_rest_joints") is not None else None
        gt_parents = np.asarray(meta["gt_parents"], dtype=np.int64) if meta.get("gt_parents") is not None else None
        gt_kfs = np.asarray(meta["gt_keyframes"], dtype=np.float64) if meta.get("gt_keyframes") is not None else None
        f_masks = [_decode_mask_b64(m) for m in meta["gt_front_masks_b64"]] if meta.get("gt_front_masks_b64") else None
        s_masks = [_decode_mask_b64(m) for m in meta["gt_side_masks_b64"]] if meta.get("gt_side_masks_b64") else None
        char_h = float(meta.get("char_height_box", REST_HEIGHT))

        pred1 = parse_prediction(p1_rec["raw_output"])
        # Full score (with GT) for reporting
        vr1_full = verify_prediction(
            pred1,
            mesh_vertices=verts,
            mesh_faces=faces,
            gt_rest_joints=gt_joints,
            gt_parents=gt_parents,
            gt_keyframes=gt_kfs,
            gt_front_masks=f_masks,
            gt_side_masks=s_masks,
            expect_motion=(task != "static_rig"),
            expect_loop=meta.get("expect_loop"),
            norm_scale=char_h,
        )
        # Test-time-only score (NO GT joints/keyframes!) to decide whether to trigger visual refinement
        vr1_blind = verify_prediction(
            pred1,
            mesh_vertices=verts,
            mesh_faces=faces,
            gt_rest_joints=None,
            gt_parents=None,
            gt_keyframes=None,
            gt_front_masks=f_masks if task == "video_to_rig_anim" else None,
            gt_side_masks=s_masks if task == "video_to_rig_anim" else None,
            expect_motion=(task != "static_rig"),
            expect_loop=meta.get("expect_loop"),
            norm_scale=char_h,
        )
        needs_fix, diag_msg = _test_time_diagnostic(vr1_blind, task)
        entry = {
            "row_idx": idx,
            "id": rid,
            "task_type": task,
            "caption": str(row.get("caption", "")),
            "meta": meta,
            "pass1_raw": p1_rec["raw_output"],
            "pass1_full": vr1_full.to_dict(),
            "pass1_blind_physics": vr1_blind.physics_score,
            "triggered_refine": bool(needs_fix and verts is not None and faces is not None and pred1.joints),
            "diagnostic": diag_msg,
        }
        pass1_results.append(entry)

        if entry["triggered_refine"]:
            imgs, sys_p, _ = _extract_images_and_text(row)
            rest_img = imgs[0]
            cand_sheet = _render_candidate_midpoint(verts, faces, pred1, panel_size=224)
            compact_p1 = serialize_prediction(
                [
                    {
                        "id": j.id, "name": j.name, "role": j.role, "parent": j.parent,
                        "pos": j.pos.tolist(), "lim": j.lim.tolist(), "stiff": j.stiff, "active": j.active,
                    }
                    for j in pred1.joints
                ],
                motion=(
                    {
                        "fps": pred1.motion.fps,
                        "duration_s": pred1.motion.duration_s,
                        "loop": pred1.motion.loop,
                        "keyframes": [
                            {"t": kf.t, "contacts": kf.contacts, "pos": kf.pos.tolist()}
                            for kf in pred1.motion.keyframes
                        ],
                    }
                    if pred1.motion is not None else None
                ),
            )
            user_txt = (
                f"Task: visual_refine.\n"
                f"Image 1 shows the character's rest views. Image 2 shows the midpoint render of a flawed candidate rig+animation "
                f"for \"{entry['caption']}\". Verifier diagnostic: {diag_msg}\n"
                f"Flawed JSON:\n{compact_p1}\n"
                f"Return the repaired full rig+motion JSON fixing the defect while preserving the character's proportions and action."
            )
            refine_queue.append((len(pass1_results) - 1, [rest_img, cand_sheet], sys_p or SYSTEM_PROMPT, user_txt))

    print(f"Pass-1 evaluated {len(pass1_results)} generation rows; triggering visual refine on {len(refine_queue)} rows.", flush=True)

    pass2_raw_map: dict[int, str] = {}
    if refine_queue:
        model, processor = _load_model_and_processor(args.model, args.adapter, args.revision, args.chat_template)
        for start in range(0, len(refine_queue), max(1, args.batch_size)):
            chunk = refine_queue[start : start + max(1, args.batch_size)]
            outs = _generate_batch(
                model,
                processor,
                [(imgs, sp, ut) for _, imgs, sp, ut in chunk],
                seed=args.seed * 10000 + start,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )
            for (entry_i, _, _, _), out_txt in zip(chunk, outs, strict=True):
                pass2_raw_map[entry_i] = out_txt
            print(f"  refined {min(start + len(chunk), len(refine_queue))}/{len(refine_queue)} ({time.time() - t0:.1f}s)", flush=True)

    # Score Pass-2 with test-time acceptance guard (keep Pass-2 only if valid AND blind physics+silhouette improves!)
    records_out: list[dict[str, Any]] = []
    saved_preds: list[dict[str, Any]] = []
    by_task_p1: dict[str, list[dict[str, Any]]] = {}
    by_task_p2: dict[str, list[dict[str, Any]]] = {}
    accepted_count = 0

    for ei, entry in enumerate(pass1_results):
        p1_m = entry["pass1_full"]
        p2_m = p1_m
        final_raw = entry["pass1_raw"]
        accepted = False

        if ei in pass2_raw_map:
            meta = entry["meta"]
            verts = np.asarray(meta["vertices"], dtype=np.float64) if meta.get("vertices") is not None else None
            faces = np.asarray(meta["faces"], dtype=np.int64) if meta.get("faces") is not None else None
            gt_joints = np.asarray(meta["gt_rest_joints"], dtype=np.float64) if meta.get("gt_rest_joints") is not None else None
            gt_parents = np.asarray(meta["gt_parents"], dtype=np.int64) if meta.get("gt_parents") is not None else None
            gt_kfs = np.asarray(meta["gt_keyframes"], dtype=np.float64) if meta.get("gt_keyframes") is not None else None
            f_masks = [_decode_mask_b64(m) for m in meta["gt_front_masks_b64"]] if meta.get("gt_front_masks_b64") else None
            s_masks = [_decode_mask_b64(m) for m in meta["gt_side_masks_b64"]] if meta.get("gt_side_masks_b64") else None
            char_h = float(meta.get("char_height_box", REST_HEIGHT))
            task = entry["task_type"]

            pred2 = parse_prediction(pass2_raw_map[ei])
            vr2_blind = verify_prediction(
                pred2,
                mesh_vertices=verts,
                mesh_faces=faces,
                gt_rest_joints=None,
                gt_parents=None,
                gt_keyframes=None,
                gt_front_masks=f_masks if task == "video_to_rig_anim" else None,
                gt_side_masks=s_masks if task == "video_to_rig_anim" else None,
                expect_motion=(task != "static_rig"),
                expect_loop=meta.get("expect_loop"),
                norm_scale=char_h,
            )
            # Honest test-time verifier acceptance: accept Pass-2 iff valid tree and blind physics score improved!
            if vr2_blind.valid_json and vr2_blind.valid_tree and vr2_blind.physics_score >= entry["pass1_blind_physics"]:
                vr2_full = verify_prediction(
                    pred2,
                    mesh_vertices=verts,
                    mesh_faces=faces,
                    gt_rest_joints=gt_joints,
                    gt_parents=gt_parents,
                    gt_keyframes=gt_kfs,
                    gt_front_masks=f_masks,
                    gt_side_masks=s_masks,
                    expect_motion=(task != "static_rig"),
                    expect_loop=meta.get("expect_loop"),
                    norm_scale=char_h,
                )
                p2_m = vr2_full.to_dict()
                final_raw = pass2_raw_map[ei]
                accepted = True
                accepted_count += 1

        tname = entry["task_type"]
        by_task_p1.setdefault(tname, []).append(p1_m)
        by_task_p2.setdefault(tname, []).append(p2_m)
        records_out.append({
            "id": entry["id"],
            "task_type": tname,
            "triggered_refine": entry["triggered_refine"],
            "accepted_refine": accepted,
            "diagnostic": entry["diagnostic"],
            "pass1_composite": p1_m["composite_score"],
            "pass2_composite": p2_m["composite_score"],
            "pass1_physics": p1_m["physics_score"],
            "pass2_physics": p2_m["physics_score"],
        })
        if args.save_preds:
            saved_preds.append({
                "id": entry["id"],
                "task_type": tname,
                "caption": entry["caption"],
                "composite_score": p2_m["composite_score"],
                "accepted_refine": accepted,
                "raw_output": final_raw,
            })

    def _agg(dlist: list[dict[str, Any]]) -> dict[str, Any]:
        def _m(k: str) -> float | None:
            vs = [float(d[k]) for d in dlist if d.get(k) is not None]
            return float(np.mean(vs)) if vs else None
        return {
            "n": len(dlist),
            "composite_score": _m("composite_score"),
            "rig_score": _m("rig_score"),
            "motion_score": _m("motion_score"),
            "physics_score": _m("physics_score"),
            "silhouette_iou_mean": _m("silhouette_iou_mean"),
            "bone_length_drift": _m("bone_length_drift"),
            "floor_penetration_share": _m("floor_penetration_share"),
        }

    all_p1 = [d for ds in by_task_p1.values() for d in ds]
    all_p2 = [d for ds in by_task_p2.values() for d in ds]
    summary = {
        "model": args.model,
        "adapter": args.adapter,
        "dataset": args.dataset,
        "num_rows": len(pass1_results),
        "triggered_refine": len(refine_queue),
        "accepted_refine": accepted_count,
        "elapsed_s": round(time.time() - t0, 2),
        "pass1_overall": _agg(all_p1),
        "pass2_overall": _agg(all_p2),
        "by_task": {
            t: {"pass1": _agg(by_task_p1[t]), "pass2": _agg(by_task_p2[t])}
            for t in sorted(by_task_p1.keys())
        },
        "records": records_out,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    if args.save_preds and saved_preds:
        sp = Path(args.save_preds)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text("\n".join(json.dumps(x) for x in saved_preds) + "\n")

    compact = {k: v for k, v in summary.items() if k != "records"}
    print("MOTIONRIG_REFINE_LOOP_SUMMARY:", json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
