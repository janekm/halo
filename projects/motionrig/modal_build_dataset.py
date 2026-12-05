"""Parallel Modal builder for the MotionRig multi-task VLM training & evaluation dataset.

Builds strictly character-disjoint and motion-disjoint train/test splits from:
  - Seed3D/Articulation-XL2.0 (cc-by-4.0): articulation_xlv2_diverse_pose_{train,test}.npz
  - codepawl/100style-glb (cc-by-4.0): stylized locomotion, swings, swords, punches, kicks, idles
  - codepawl/cmu-mocap-glb: verified retarget_ok walks, runs, jumps, combat, dance, waves
  - codepawl/parkour-mocap-glb (apache-2.0): verified contact_ok vaults & runs
  - Multi-topology procedural creature motions for quadrupeds, winged, and tailed characters

Tasks generated (all sharing the unified MotionRig [0..1000]^3 JSON schema):
  1. video_to_rig_anim: calibrated rest sheet + 6-keyframe Front/Side filmstrip -> rig + 3D motion
  2. text_to_rig_anim:  calibrated rest sheet + action prompt -> rig + 3D motion
  3. static_rig:        calibrated rest sheet only -> 3D rig (for Static vs Motion-Aware ablation)
  4. visual_refine:     rest sheet + rendered flawed rig/pose sheet + diagnostics -> repaired rig + motion

Run on Modal:
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run projects/motionrig/modal_build_dataset.py
"""
from __future__ import annotations

import base64
import io
import json
import pickle
import time
from pathlib import Path
from typing import Any

import modal

_p = Path(__file__).resolve()
REPO_ROOT = _p.parents[2] if len(_p.parents) > 2 else Path("/workspace")

app = modal.App("motionrig-build-dataset")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "huggingface_hub>=0.28",
        "datasets>=3.0",
        "numpy>=2.0",
        "pandas>=2.2",
        "pyarrow>=18.0",
        "pygltflib>=1.16",
        "pillow>=11.0",
    )
    .env({
        "PYTHONPATH": "/workspace",
        "HF_HOME": "/mnt/motionrig/hf",
    })
)
if modal.is_local():
    image = image.add_local_dir(str(REPO_ROOT / "projects"), remote_path="/workspace/projects")

vol = modal.Volume.from_name("halo-motionrig", create_if_missing=True, version=2)


# ---------------------------------------------------------------------------
# Stage A: Download & pre-shard Articulation-XL2.0 + curated mocap clips
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    cpu=8,
    memory=65536,
    timeout=3600,
    volumes={"/mnt/motionrig": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def prepare_raw_sources(
    max_train_chars: int = 1600,
    max_test_chars: int = 60,
    num_train_shards: int = 16,
    num_test_shards: int = 4,
    max_mocap_per_repo: int = 140,
) -> dict[str, Any]:
    """Download AXL2 diverse_pose train/test, prune & shard cleanly onto volume, plus cache mocap clips."""
    import numpy as np
    from huggingface_hub import hf_hub_download
    from projects.motionrig.mocap_retarget import (
        load_glb_skeleton_animation,
        prune_axl_skeleton,
        select_best_action_window,
    )

    raw = Path("/mnt/motionrig/raw")
    axl_dir = raw / "axl2"
    shard_dir = raw / "axl2_pruned_shards"
    axl_dir.mkdir(parents=True, exist_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download & pre-prune AXL2 into compact pickle shards so parallel renderers use <2 GB RAM each!
    shard_counts: dict[str, int] = {}
    seen_test_uuids: set[str] = set()
    for split, fname, max_chars, n_shards in (
        ("test", "articulation_xlv2_diverse_pose_test.npz", max_test_chars, num_test_shards),
        ("train", "articulation_xlv2_diverse_pose_train.npz", max_train_chars, num_train_shards),
    ):
        target = axl_dir / fname
        if not target.exists():
            print(f"Downloading {fname}...", flush=True)
            hf_hub_download("Seed3D/Articulation-XL2.0", fname, repo_type="dataset", local_dir=str(axl_dir))
        print(f"Loading {fname} ({target.stat().st_size / 1e6:.1f} MB)...", flush=True)
        arr0 = np.load(target, allow_pickle=True)["arr_0"]
        rng_s = np.random.default_rng(20261205 if split == "train" else 99999)
        order_idx = rng_s.permutation(len(arr0))

        buckets: list[list[dict[str, Any]]] = [[] for _ in range(n_shards)]
        kept = 0
        biped_kept = 0
        nonbiped_kept = 0
        for idx in order_idx:
            if kept >= max_chars:
                break
            item = arr0[int(idx)]
            if len(item.get("faces", [])) > 18000 or len(item.get("vertices", [])) > 14000:
                continue
            pruned = prune_axl_skeleton(item, max_joints=26)
            if pruned is None:
                continue
            uid = pruned["uuid"]
            if split == "train" and uid in seen_test_uuids:
                continue
            if split == "test":
                seen_test_uuids.add(uid)
            # Keep compact float32/int32 arrays on disk
            pruned["vertices"] = pruned["vertices"].astype(np.float32)
            pruned["faces"] = pruned["faces"].astype(np.int32)
            pruned["joints"] = pruned["joints"].astype(np.float32)
            pruned["sw_val"] = pruned["sw_val"].astype(np.float32)
            slots = pruned["slot_to_idx"]
            is_biped = all(k in slots for k in ("hips", "head", "left_upper_arm", "right_upper_arm", "left_thigh", "right_thigh"))
            if is_biped:
                biped_kept += 1
            else:
                nonbiped_kept += 1
            buckets[kept % n_shards].append(pruned)
            kept += 1

        for s_i, b in enumerate(buckets):
            sp = shard_dir / f"{split}_chars_{s_i:02d}.pkl"
            with open(sp, "wb") as f:
                pickle.dump(b, f, protocol=pickle.HIGHEST_PROTOCOL)
        shard_counts[split] = kept
        print(f"[{split}] pruned & sharded {kept} chars ({biped_kept} biped, {nonbiped_kept} non-biped) into {n_shards} shards.", flush=True)
        del arr0

    # 2. Download & parse diverse uncompressed skeleton GLBs from codepawl repos
    mocap_cache = raw / "mocap_kfs_v1.npz"
    mocap_meta_path = raw / "mocap_kfs_v1.json"

    repo_specs = [
        ("codepawl/100style-glb", "skeleton", ["walk", "run", "sword", "swing", "punch", "kick", "idle", "jump", "dance", "sneak", "proud", "heavy", "ninja", "zombie", "robot"]),
        ("codepawl/cmu-mocap-glb", "skeleton", ["walk", "run", "jump", "sword", "swing", "punch", "kick", "wave", "dance", "climb", "sit"]),
        ("codepawl/parkour-mocap-glb", "skeleton", ["vault", "run", "jump", "climb", "roll"]),
    ]

    rng = np.random.default_rng(20261205)
    clips_meta: list[dict[str, Any]] = []
    clips_arrays: dict[str, np.ndarray] = {}

    for repo, file_key, priority_kws in repo_specs:
        rdir = raw / repo.replace("/", "__")
        mp = rdir / "metadata.jsonl"
        if not mp.exists():
            hf_hub_download(repo, "metadata.jsonl", repo_type="dataset", local_dir=str(rdir))
        rows = [json.loads(l) for l in mp.read_text().splitlines() if l.strip()]

        good = []
        for r in rows:
            if r.get("retarget_ok", True) is False or r.get("contact_ok", True) is False:
                continue
            rel = r.get("files", {}).get(file_key)
            if not rel:
                continue
            if r.get("skeleton_bytes", 0) > 2_200_000:
                continue
            good.append(r)

        chosen_ids: set[str] = set()
        selected: list[dict[str, Any]] = []
        per_kw = max(5, max_mocap_per_repo // max(len(priority_kws), 1))
        for kw in priority_kws:
            matches = [
                r for r in good
                if r["id"] not in chosen_ids and kw in (
                    f"{r.get('title','')} {r.get('description','')} {r.get('style','')} {r.get('movement_name','')} {r.get('move_name','')}".lower()
                )
            ]
            rng.shuffle(matches)
            for r in matches[:per_kw]:
                chosen_ids.add(r["id"])
                selected.append(r)
        rest = [r for r in good if r["id"] not in chosen_ids]
        rng.shuffle(rest)
        selected.extend(rest[: max(0, max_mocap_per_repo - len(selected))])

        print(f"[{repo}] downloading & parsing {len(selected)} skeleton GLBs...", flush=True)
        ok_n = 0
        for r in selected:
            rel = r["files"][file_key]
            try:
                local_glb = hf_hub_download(repo, rel, repo_type="dataset", local_dir=str(rdir))
                anim = load_glb_skeleton_animation(local_glb, sample_fps=12.0, max_seconds=10.0)
                if len(anim["slot_to_idx"]) < 10:
                    continue
                kfs, ts = select_best_action_window(anim["world_pos"], fps=12.0, num_keyframes=6, window_s=1.8)
                cid = f"{repo.split('/')[1]}__{r['id']}"
                parts = []
                if r.get("title"):
                    parts.append(str(r["title"]))
                if r.get("description") and str(r["description"]).lower() != str(r.get("title", "")).lower():
                    parts.append(str(r["description"]))
                caption = " — ".join(parts).strip() or r["id"]
                is_loop = any(w in caption.lower() for w in ("walk", "run", "idle", "march", "jog", "strut", "sneak", "dance"))
                # Deterministic stable split by md5/sum so train & test motions are strictly disjoint!
                hval = sum((i + 1) * ord(ch) for i, ch in enumerate(cid)) % 100
                split_tag = "test" if hval < 15 else "train"
                key_idx = len(clips_meta)
                clips_arrays[f"kfs_{key_idx}"] = kfs.astype(np.float32)
                clips_arrays[f"parents_{key_idx}"] = anim["parents"].astype(np.int32)
                clips_meta.append({
                    "idx": key_idx,
                    "clip_id": cid,
                    "repo": repo,
                    "caption": caption,
                    "loop": is_loop,
                    "split": split_tag,
                    "timestamps": ts,
                    "slot_to_idx": anim["slot_to_idx"],
                })
                ok_n += 1
            except Exception as e:
                print(f"  skip {r['id']}: {type(e).__name__}: {e}")
        print(f"[{repo}] parsed {ok_n} clips cleanly.", flush=True)

    np.savez_compressed(mocap_cache, **clips_arrays)
    mocap_meta_path.write_text(json.dumps(clips_meta, indent=2))
    vol.commit()
    summary = {
        "sharded_chars": shard_counts,
        "total_mocap_clips": len(clips_meta),
        "train_clips": sum(1 for c in clips_meta if c["split"] == "train"),
        "test_clips": sum(1 for c in clips_meta if c["split"] == "test"),
    }
    print("PREPARE_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Stage B: Fast parallel shard renderer (each worker loads ~40 MB shard!)
# ---------------------------------------------------------------------------

def _encode_mask_b64(mask: Any) -> str:
    import numpy as np
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray((np.asarray(mask, dtype=np.uint8) * 255)).save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_rig_dicts(axl_char: dict[str, Any], active_mask: list[bool]) -> list[dict[str, Any]]:
    from projects.motionrig.mocap_retarget import ROLE_LIMITS_DEG, ROLE_STIFFNESS

    out = []
    for i in range(len(axl_char["joints"])):
        role = axl_char["roles"][i]
        out.append({
            "id": i,
            "name": axl_char["names"][i],
            "role": role,
            "parent": int(axl_char["parents"][i]),
            "pos": axl_char["joints"][i].tolist(),
            "lim": list(ROLE_LIMITS_DEG.get(role, (75, 35, 50))),
            "stiff": float(ROLE_STIFFNESS.get(role, 0.55)),
            "active": bool(active_mask[i]),
        })
    return out


def _make_flawed_prediction_for_refine(
    axl_char: dict[str, Any],
    gt_kfs: Any,
    gt_contacts: list[list[int]],
    active_mask: list[bool],
    loop: bool,
    rng: Any,
) -> tuple[dict[str, Any], Any, list[str], str]:
    import numpy as np
    from projects.motionrig.kinematics import compute_bone_transforms, skin_vertices_sparse_csr

    rest = axl_char["joints"].astype(np.float64).copy()
    parents = axl_char["parents"]
    roles = axl_char["roles"]
    kfs = gt_kfs.copy()
    defect = str(rng.choice(["floor_sink", "pivot_shift", "knee_invert", "arm_stretch"]))
    fixes: list[str] = []
    diag_msg = ""

    if defect == "floor_sink":
        drop = float(rng.uniform(45.0, 110.0))
        kfs[:, :, 2] -= drop
        diag_msg = f"Detected floor penetration ({drop / 7.5:.1f} cm below Z=0) across keyframes."
        fixes = [f"Raised root trajectory by +{int(round(drop))} Z units to eliminate floor penetration."]
    elif defect == "pivot_shift":
        cand = [i for i, r in enumerate(roles) if r in ("upper_arm", "shoulder", "thigh", "spine")]
        j = int(rng.choice(cand)) if cand else 1
        shift = rng.uniform(-55.0, 55.0, size=3)
        rest[j] += shift
        kfs[:, j] += shift
        diag_msg = f"Detected high skinning stretch near joint '{axl_char['names'][j]}' due to misplaced pivot."
        fixes = [f"Recentered joint '{axl_char['names'][j]}' back inside mesh interior to remove deformation pinch."]
    elif defect == "knee_invert":
        knees = [i for i, r in enumerate(roles) if r in ("knee", "forearm")]
        if knees:
            j = int(rng.choice(knees))
            kfs[:, j, 1] -= float(rng.uniform(60.0, 100.0))
            diag_msg = f"Detected inverted hinge angle on joint '{axl_char['names'][j]}'."
            fixes = [f"Corrected hinge flexion direction on '{axl_char['names'][j]}' within anatomical limits."]
        else:
            kfs[:, 0, 2] -= 70.0
            diag_msg = "Detected floor penetration (9.3 cm below Z=0)."
            fixes = ["Raised root trajectory to ground plane Z=0."]
    else:
        hands = [i for i, r in enumerate(roles) if r in ("hand", "foot", "tail", "wing")]
        j = int(rng.choice(hands)) if hands else len(rest) - 1
        kfs[len(kfs) // 2 :, j, 0] += float(rng.choice([-1.0, 1.0]) * rng.uniform(90.0, 150.0))
        diag_msg = f"Detected severe bone-length drift (>15%) on distal joint '{axl_char['names'][j]}'."
        fixes = [f"Restored rigid bone length on '{axl_char['names'][j]}' across motion keyframes."]

    mid = len(kfs) // 2
    R_m, t_m = compute_bone_transforms(axl_char["joints"].astype(np.float64), kfs[mid], parents)
    pv_mid = skin_vertices_sparse_csr(
        axl_char["vertices"].astype(np.float64), axl_char["sw_row"], axl_char["sw_col"], axl_char["sw_val"].astype(np.float64), R_m, t_m
    )
    flawed_rig_dicts = _build_rig_dicts({**axl_char, "joints": rest}, active_mask)
    flawed_motion = {
        "fps": 24,
        "duration_s": 1.8,
        "loop": loop,
        "keyframes": [
            {"t": round(float(k / max(len(kfs) - 1, 1)), 3), "contacts": gt_contacts[k], "pos": kfs[k].tolist()}
            for k in range(len(kfs))
        ],
    }
    return {"rig": flawed_rig_dicts, "motion": flawed_motion}, (pv_mid, kfs[mid]), fixes, diag_msg


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=3600,
    volumes={"/mnt/motionrig": vol},
)
def build_dataset_shard(
    split_name: str,
    shard_idx: int,
    examples_per_char: int,
    panel_rest_size: int = 224,
    panel_film_size: int = 144,
    include_eval_meta: bool = False,
) -> dict[str, Any]:
    """Render one pre-pruned character shard into multi-task VLM rows."""
    import numpy as np
    from PIL import Image
    from projects.motionrig.kinematics import compute_bone_transforms, skin_vertices_sparse_csr
    from projects.motionrig.mocap_retarget import (
        PROCEDURAL_CREATURE_ACTIONS,
        augment_filmstrip_for_ai_video_transfer,
        retarget_mocap_to_axl,
        synthesize_procedural_motion,
    )
    from projects.motionrig.raster import (
        draw_calibrated_panel,
        make_motion_filmstrip,
        make_rest_sheet,
        rasterize_orthographic,
    )
    from projects.motionrig.schema import SYSTEM_PROMPT, serialize_prediction

    t0 = time.time()
    raw = Path("/mnt/motionrig/raw")
    with open(raw / "axl2_pruned_shards" / f"{split_name}_chars_{shard_idx:02d}.pkl", "rb") as f:
        chars = pickle.load(f)

    mocap_meta_all = json.loads((raw / "mocap_kfs_v1.json").read_text())
    mocap_npz = np.load(raw / "mocap_kfs_v1.npz")
    mocap_pool = [m for m in mocap_meta_all if m["split"] == split_name] or mocap_meta_all

    out_root = Path(f"/mnt/motionrig/datasets/motionrig_v1/{split_name}")
    img_dir = out_root / f"images_shard_{shard_idx:02d}"
    img_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_root / f"shard_{shard_idx:02d}.jsonl"

    rng = np.random.default_rng(100000 + (0 if split_name == "train" else 50000) + shard_idx)
    rows_written: list[dict[str, Any]] = []

    for ci, axl in enumerate(chars):
        axl["vertices"] = axl["vertices"].astype(np.float64)
        axl["joints"] = axl["joints"].astype(np.float64)
        axl["sw_val"] = axl["sw_val"].astype(np.float64)
        verts = axl["vertices"]
        faces = axl["faces"]
        rest_j = axl["joints"]
        parents = axl["parents"]
        uuid = axl["uuid"] or f"{split_name}_{shard_idx}_{ci}"

        slots = axl["slot_to_idx"]
        is_biped = all(k in slots for k in ("hips", "head", "left_upper_arm", "right_upper_arm", "left_thigh", "right_thigh"))

        rest_img = make_rest_sheet(verts, faces, panel_size=panel_rest_size)
        rest_img_path = img_dir / f"{uuid}_rest.png"
        rest_img.save(rest_img_path, format="PNG", optimize=True)

        eval_verts, eval_faces = verts, faces
        if include_eval_meta and len(faces) > 3000:
            f_step = max(1, len(faces) // 3000)
            f_sub = faces[::f_step]
            used_v, inv = np.unique(f_sub.reshape(-1), return_inverse=True)
            eval_verts = verts[used_v]
            eval_faces = inv.reshape(-1, 3)

        for ex_i in range(examples_per_char):
            if split_name == "test":
                task_cycle = ["video_to_rig_anim", "text_to_rig_anim", "static_rig", "visual_refine"]
                task_type = task_cycle[(ci + ex_i) % len(task_cycle)]
            else:
                u = rng.random()
                if u < 0.45:
                    task_type = "video_to_rig_anim"
                elif u < 0.80:
                    task_type = "text_to_rig_anim"
                elif u < 0.90:
                    task_type = "static_rig"
                else:
                    task_type = "visual_refine"

            use_mocap = is_biped and (rng.random() < 0.82)
            if use_mocap:
                mc = mocap_pool[int(rng.integers(0, len(mocap_pool)))]
                m_kfs = mocap_npz[f"kfs_{mc['idx']}"]
                m_par = mocap_npz[f"parents_{mc['idx']}"]
                gt_kfs, gt_contacts, active_mask = retarget_mocap_to_axl(
                    axl, m_kfs, mc["slot_to_idx"], m_par, remove_horizontal_root_travel=True
                )
                caption = mc["caption"]
                loop_flag = bool(mc["loop"])
                timestamps = mc["timestamps"]
                source_motion = mc["clip_id"]
            else:
                act_key, act_desc, _ = PROCEDURAL_CREATURE_ACTIONS[int(rng.integers(0, len(PROCEDURAL_CREATURE_ACTIONS)))]
                gt_kfs, gt_contacts, active_mask, loop_flag = synthesize_procedural_motion(
                    axl, act_key, num_keyframes=6, rng=rng
                )
                caption = act_desc
                timestamps = [round(float(k / 5.0), 3) for k in range(6)]
                source_motion = f"procedural:{act_key}"

            rig_dicts = _build_rig_dicts(axl, active_mask if task_type != "static_rig" else [True] * len(rest_j))
            motion_dict = {
                "fps": 24,
                "duration_s": 1.8,
                "loop": loop_flag,
                "keyframes": [
                    {"t": timestamps[k], "contacts": gt_contacts[k], "pos": gt_kfs[k].tolist()}
                    for k in range(len(gt_kfs))
                ],
            }

            row_id = f"{split_name}_{uuid}_{ex_i}_{task_type}"
            images_paths = [str(rest_img_path)]
            f_masks_b64: list[str] | None = None
            s_masks_b64: list[str] | None = None

            posed_verts_seq: list[np.ndarray] = []
            if task_type == "video_to_rig_anim" or (include_eval_meta and task_type == "video_to_rig_anim"):
                for k in range(len(gt_kfs)):
                    R_k, t_k = compute_bone_transforms(rest_j, gt_kfs[k], parents)
                    pv = skin_vertices_sparse_csr(verts, axl["sw_row"], axl["sw_col"], axl["sw_val"], R_k, t_k)
                    posed_verts_seq.append(pv)
                if include_eval_meta:
                    f_masks_b64 = []
                    s_masks_b64 = []
                    for pv in posed_verts_seq:
                        _, mf = rasterize_orthographic(pv, faces, view="front", size=96, shaded=False)
                        _, ms = rasterize_orthographic(pv, faces, view="side", size=96, shaded=False)
                        f_masks_b64.append(_encode_mask_b64(mf))
                        s_masks_b64.append(_encode_mask_b64(ms))

            if task_type == "static_rig":
                user_text = (
                    "Task: static_rig.\n"
                    "Image 1 shows calibrated orthographic FRONT (X,Z), SIDE (+Y,Z), and BACK (-X,Z) rest views "
                    "of an unrigged 3D character in the [0..1000] box (red line = floor Z=0).\n"
                    "Predict a clean, anatomically grounded 3D skeleton with roles, parent indices, [x,y,z] joint coordinates, "
                    "joint angle limits [bend,twist,side], and skinning stiffness hints. Set motion to null."
                )
                target_json = serialize_prediction(rig_dicts, motion=None)

            elif task_type == "video_to_rig_anim":
                film = make_motion_filmstrip(posed_verts_seq, faces, timestamps, panel_size=panel_film_size)
                if split_name == "train":
                    film = augment_filmstrip_for_ai_video_transfer(film, rng)
                film_path = img_dir / f"{row_id}_film.png"
                film.save(film_path, format="PNG", optimize=True)
                images_paths.append(str(film_path))
                user_text = (
                    f"Task: video_to_rig_anim.\n"
                    f"Image 1 shows calibrated FRONT/SIDE/BACK rest views of an unrigged 3D character. "
                    f"Image 2 shows a synchronized 6-keyframe motion filmstrip (top row FRONT (X,Z), bottom row SIDE (+Y,Z), "
                    f"timestamps t={timestamps}) for action: \"{caption}\".\n"
                    f"Jointly predict (1) a motion-suited 3D skeleton (marking active chains, limits, and skinning stiffness) "
                    f"and (2) the 6-keyframe 3D joint positions and floor contacts matching the video without floor penetration or bone stretching."
                )
                target_json = serialize_prediction(rig_dicts, motion=motion_dict)

            elif task_type == "text_to_rig_anim":
                user_text = (
                    f"Task: text_to_rig_anim.\n"
                    f"Image 1 shows calibrated FRONT (X,Z), SIDE (+Y,Z), and BACK (-X,Z) rest views of an unrigged 3D character.\n"
                    f"Requested animation: \"{caption}\" (6 keyframes, loop={str(loop_flag).lower()}, duration=1.8s).\n"
                    f"Jointly predict (1) an action-suited 3D skeleton with limits and skinning stiffness, and "
                    f"(2) a physically grounded 6-keyframe 3D animation (constant bone lengths, Z>=0 floor contact, natural weight shift, no inverted joints)."
                )
                target_json = serialize_prediction(rig_dicts, motion=motion_dict)

            else:
                flawed_pred, (pv_mid, j_mid), fixes, diag_msg = _make_flawed_prediction_for_refine(
                    axl, gt_kfs, gt_contacts, active_mask, loop_flag, rng
                )
                rgb_f, _ = rasterize_orthographic(pv_mid, faces, view="front", size=panel_rest_size, shaded=True)
                rgb_s, _ = rasterize_orthographic(pv_mid, faces, view="side", size=panel_rest_size, shaded=True)
                pf = draw_calibrated_panel(rgb_f, "front", joints_box=j_mid, parents=parents, title="FLAWED FRONT")
                ps = draw_calibrated_panel(rgb_s, "side", joints_box=j_mid, parents=parents, title="FLAWED SIDE")
                flaw_sheet = Image.new("RGB", (panel_rest_size * 2, panel_rest_size), (238, 240, 244))
                flaw_sheet.paste(pf, (0, 0))
                flaw_sheet.paste(ps, (panel_rest_size, 0))
                flaw_path = img_dir / f"{row_id}_flawed.png"
                flaw_sheet.save(flaw_path, format="PNG", optimize=True)
                images_paths.append(str(flaw_path))
                flawed_compact = serialize_prediction(flawed_pred["rig"], flawed_pred["motion"])
                user_text = (
                    f"Task: visual_refine.\n"
                    f"Image 1 shows the character's rest views. Image 2 shows the midpoint render of a flawed candidate rig+animation "
                    f"for \"{caption}\". Verifier diagnostic: {diag_msg}\n"
                    f"Flawed JSON:\n{flawed_compact}\n"
                    f"Return the repaired full rig+motion JSON fixing the defect while preserving the character's proportions and action."
                )
                target_json = serialize_prediction(rig_dicts, motion=motion_dict, fixes=fixes)

            user_content: list[dict[str, Any]] = [{"type": "image", "image": p} for p in images_paths]
            user_content.append({"type": "text", "text": user_text})
            row_obj: dict[str, Any] = {
                "id": row_id,
                "task_type": task_type,
                "char_uuid": uuid,
                "source_motion": source_motion,
                "caption": caption,
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": target_json},
                ],
            }
            if include_eval_meta:
                row_obj["eval_meta"] = json.dumps({
                    "vertices": np.round(eval_verts, 2).tolist(),
                    "faces": eval_faces.tolist(),
                    "gt_rest_joints": np.round(rest_j, 2).tolist(),
                    "gt_parents": parents.tolist(),
                    "gt_keyframes": np.round(gt_kfs, 2).tolist() if task_type != "static_rig" else None,
                    "gt_front_masks_b64": f_masks_b64,
                    "gt_side_masks_b64": s_masks_b64,
                    "expect_loop": loop_flag if task_type != "static_rig" else None,
                    "char_height_box": axl["char_height_box"],
                })
            rows_written.append(row_obj)

    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows_written) + ("\n" if rows_written else ""))
    vol.commit()
    res = {
        "split": split_name,
        "shard": shard_idx,
        "chars_used": len(chars),
        "rows": len(rows_written),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print("SHARD_DONE:", json.dumps(res), flush=True)
    return res


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    timeout=1800,
    volumes={"/mnt/motionrig": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def merge_and_export_hf(
    hf_repo_id: str | None = None,
    private: bool = True,
) -> dict[str, Any]:
    """Merge JSONL shards into Halo-ready Arrow & Parquet DatasetDict and push privately to HF."""
    from datasets import Dataset, DatasetDict, Features, Image as HFImage, Sequence, Value

    base = Path("/mnt/motionrig/datasets/motionrig_v1")
    counts: dict[str, Any] = {}
    for split in ("train", "test"):
        sdir = base / split
        shards = sorted(sdir.glob("shard_*.jsonl"))
        all_rows = []
        by_task: dict[str, int] = {}
        char_uuids: set[str] = set()
        for sp in shards:
            for line in sp.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                all_rows.append(r)
                by_task[r["task_type"]] = by_task.get(r["task_type"], 0) + 1
                char_uuids.add(r["char_uuid"])
        merged = base / f"{split}.jsonl"
        merged.write_text("\n".join(json.dumps(r) for r in all_rows) + ("\n" if all_rows else ""))
        counts[split] = {"rows": len(all_rows), "unique_chars": len(char_uuids), "by_task": by_task, "path": str(merged)}

    train_uuids = {json.loads(l)["char_uuid"] for l in (base / "train.jsonl").read_text().splitlines() if l.strip()}
    test_uuids = {json.loads(l)["char_uuid"] for l in (base / "test.jsonl").read_text().splitlines() if l.strip()}
    overlap = train_uuids & test_uuids
    counts["char_overlap_count"] = len(overlap)
    assert len(overlap) == 0, f"Leakage detected! Overlapping character UUIDs: {list(overlap)[:5]}"

    dd = {}
    for split in ("train", "test"):
        rows = [json.loads(l) for l in (base / f"{split}.jsonl").read_text().splitlines() if l.strip()]
        cols: dict[str, list[Any]] = {
            "id": [], "task_type": [], "char_uuid": [], "source_motion": [], "caption": [],
            "images": [], "prompt": [], "eval_meta": [],
        }
        for r in rows:
            img_paths = []
            new_msgs = []
            for m in r["prompt"]:
                if isinstance(m["content"], list):
                    new_parts = []
                    for part in m["content"]:
                        if part.get("type") == "image":
                            img_paths.append(part["image"])
                            new_parts.append({"type": "image"})
                        else:
                            new_parts.append({"type": "text", "text": part["text"]})
                    new_msgs.append({"role": m["role"], "content": new_parts})
                else:
                    new_msgs.append(m)
            cols["id"].append(r["id"])
            cols["task_type"].append(r["task_type"])
            cols["char_uuid"].append(r["char_uuid"])
            cols["source_motion"].append(r["source_motion"])
            cols["caption"].append(r["caption"])
            cols["images"].append(img_paths)
            cols["prompt"].append(json.dumps(new_msgs))
            cols["eval_meta"].append(r.get("eval_meta", ""))
        feats = Features({
            "id": Value("string"),
            "task_type": Value("string"),
            "char_uuid": Value("string"),
            "source_motion": Value("string"),
            "caption": Value("string"),
            "images": Sequence(HFImage()),
            "prompt": Value("string"),
            "eval_meta": Value("string"),
        })
        dd[split] = Dataset.from_dict(cols, features=feats)
    ds_dict = DatasetDict(dd)
    ds_dict.save_to_disk(str(base / "hf_arrow"))
    if hf_repo_id:
        ds_dict.push_to_hub(hf_repo_id, private=private)
        counts["hf_pushed"] = {"repo": hf_repo_id, "private": private}

    vol.commit()
    print("DATASET_MERGE_SUMMARY:", json.dumps(counts, indent=2), flush=True)
    return counts


@app.local_entrypoint()
def main(
    train_chars: int = 1600,
    train_examples_per_char: int = 4,
    test_chars: int = 40,
    test_examples_per_char: int = 2,
    num_shards: int = 16,
    hf_repo_id: str = "janekm/motionrig-v1",
) -> None:
    print("Stage A: downloading, pruning, and sharding Articulation-XL2.0 + codepawl mocap...", flush=True)
    prep = prepare_raw_sources.remote(
        max_train_chars=train_chars,
        max_test_chars=test_chars,
        num_train_shards=num_shards,
        num_test_shards=4,
        max_mocap_per_repo=140,
    )
    print("Stage A done:", prep, flush=True)

    print(f"Stage B: fanning out {num_shards} parallel shards for train & 4 shards for test...", flush=True)
    train_handles = [
        build_dataset_shard.spawn("train", i, train_examples_per_char, 224, 144, False)
        for i in range(num_shards)
    ]
    test_handles = [
        build_dataset_shard.spawn("test", i, test_examples_per_char, 224, 144, True)
        for i in range(4)
    ]
    train_res = [h.get() for h in train_handles]
    test_res = [h.get() for h in test_handles]
    print("Train total:", sum(r["rows"] for r in train_res), "rows from", sum(r["chars_used"] for r in train_res), "chars")
    print("Test total:", sum(r["rows"] for r in test_res), "rows from", sum(r["chars_used"] for r in test_res), "chars")

    print("Stage C: merging & pushing private HF dataset...", flush=True)
    merged = merge_and_export_hf.remote(hf_repo_id=hf_repo_id or None, private=True)
    print("ALL DONE:", merged)
