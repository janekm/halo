"""Stage-2 Physics & Silhouette-Verified Preference Dataset Builder for Halo VLM SMPO.

Samples K on-policy rollouts per prompt from our Stage-1 SFT Muse-Glimmer-30B checkpoint across:
  1. Synthetic train prompts (video_to_rig_anim, text_to_rig_anim, static_rig, visual_refine)
     — verified with exact 3D mesh + GT rig + GT keyframes + rendered GT Front/Side masks!
  2. Real Lakonik/pi-H3 dual-view AI videos (train split characters)
     — verified with exact 3D mesh + GT rest rig + 3D physics + REAL AI-video Front/Side silhouette IoU!

Pairs highest-scoring vs lowest-scoring candidates (with minimum verifier margin) into Halo's exact
verified VLM SMPO Arrow schema (`images`, `prompt`, `chosen`, `rejected`, `margin`, metadata) and
optionally pushes privately to HuggingFace.
"""
from __future__ import annotations

import base64
import io
import json
import os
import pickle
import time
from pathlib import Path
from typing import Any

import modal

_p = Path(__file__).resolve()
REPO_ROOT = _p.parents[2] if len(_p.parents) > 2 else Path("/workspace")

app = modal.App("motionrig-build-smpo")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({
        "PYTHONPATH": "/workspace",
        "HALO_IN_CONTAINER": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/mnt/motionrig/hf",
        "HF_DATASETS_CACHE": "/mnt/motionrig/hf/datasets",
        "TMPDIR": "/mnt/motionrig/tmp",
    })
)
if modal.is_local():
    image = (
        image
        .add_local_dir(str(REPO_ROOT / "jinja-templates"), remote_path="/workspace/jinja-templates")
        .add_local_dir(str(REPO_ROOT / "projects"), remote_path="/workspace/projects")
    )

vol = modal.Volume.from_name("halo-motionrig", create_if_missing=True, version=2)


def _decode_mask_b64(b64_str: str) -> Any:
    import numpy as np
    from PIL import Image

    raw = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(raw)).convert("L")
    return np.asarray(img) > 127


def _load_train_char_lookup() -> dict[str, dict[str, Any]]:
    shard_dir = Path("/mnt/motionrig/raw/axl2_pruned_shards")
    lookup: dict[str, dict[str, Any]] = {}
    for sp in sorted(shard_dir.glob("train_chars_*.pkl")):
        with open(sp, "rb") as f:
            for ch in pickle.load(f):
                uid = ch.get("uuid")
                if uid:
                    lookup[uid] = ch
    return lookup


def _render_gt_masks(verts: Any, faces: Any, rest_j: Any, parents: Any, kfs: Any, size: int = 96) -> tuple[list[Any], list[Any]]:
    from projects.motionrig.kinematics import (
        compute_bone_transforms,
        compute_proximity_skinning_weights,
        skin_vertices_lbs,
    )
    from projects.motionrig.raster import rasterize_orthographic

    w_idx, w_val = compute_proximity_skinning_weights(verts, rest_j, parents, top_k=4)
    f_masks = []
    s_masks = []
    for k in range(len(kfs)):
        R, t = compute_bone_transforms(rest_j, kfs[k], parents)
        pv = skin_vertices_lbs(verts, w_idx, w_val, R, t)
        _, mf = rasterize_orthographic(pv, faces, view="front", size=size, shaded=False)
        _, ms = rasterize_orthographic(pv, faces, view="side", size=size, shaded=False)
        f_masks.append(mf)
        s_masks.append(ms)
    return f_masks, s_masks


def _build_smpo_prompt_messages(num_images: int, sys_prompt: str, user_text: str) -> list[dict[str, Any]]:
    """Build Halo VLM SMPO uniform content-part message list (matches tests/common/datasets.py)."""
    user_parts: list[dict[str, Any]] = [{"type": "image", "text": None} for _ in range(num_images)]
    user_parts.append({"type": "text", "text": user_text})
    return [
        {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
        {"role": "user", "content": user_parts},
    ]


@app.function(
    image=image,
    gpu="B200",
    timeout=10800,
    volumes={"/mnt/motionrig": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def sample_smpo_shard(
    shard_idx: int,
    num_shards: int,
    model_path: str,
    train_dataset_dir: str = "/mnt/motionrig/datasets/motionrig_v1/hf_arrow",
    pih3_train_dir: str = "/mnt/motionrig/pih3_videos/train/hf_arrow",
    max_synth_prompts: int = 280,
    k_rollouts: int = 4,
    batch_prompts: int = 4,
    temperature: float = 0.8,
    min_score_gap: float = 6.0,
    gt_fallback_threshold: float = 82.0,
) -> dict[str, Any]:
    """Sample K rollouts per prompt on one B200 worker, score with 3D physics+silhouette verifier, write shard."""
    import numpy as np
    import torch
    from datasets import load_from_disk
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from projects.motionrig.eval_motionrig import _build_prompt_str, _decode_muse_answer, _extract_images_and_text
    from projects.motionrig.schema import REST_HEIGHT, parse_prediction
    from projects.motionrig.verifier import verify_prediction

    os.chdir("/workspace")
    t0 = time.time()

    # 1. Load prompts deterministically across workers
    synth_ds = load_from_disk(train_dataset_dir)["train"]
    rng = np.random.default_rng(20261206)

    # Stratify synthetic prompts across tasks so video, text, static, and refine are all well represented!
    by_task: dict[str, list[int]] = {}
    for i in range(len(synth_ds)):
        t = synth_ds[i]["task_type"]
        by_task.setdefault(t, []).append(i)

    quotas = {
        "video_to_rig_anim": int(max_synth_prompts * 0.42),
        "text_to_rig_anim": int(max_synth_prompts * 0.34),
        "static_rig": int(max_synth_prompts * 0.12),
        "visual_refine": int(max_synth_prompts * 0.12),
    }
    selected_synth: list[int] = []
    for tname, idxs in sorted(by_task.items()):
        arr = np.array(idxs)
        rng.shuffle(arr)
        q = quotas.get(tname, 40)
        selected_synth.extend(arr[:q].tolist())

    work_items: list[tuple[str, dict[str, Any]]] = [("synth", synth_ds[i]) for i in selected_synth]

    pih3_p = Path(pih3_train_dir)
    if pih3_p.exists():
        pih3_ds = load_from_disk(str(pih3_p))
        for i in range(len(pih3_ds)):
            work_items.append(("pih3", pih3_ds[i]))

    my_items = [item for idx, item in enumerate(work_items) if idx % num_shards == shard_idx]
    print(f"[shard {shard_idx}/{num_shards}] assigned {len(my_items)} prompts (total pool={len(work_items)})", flush=True)

    char_lookup = _load_train_char_lookup()

    # 2. Load Stage-1 SFT merged model
    processor = AutoProcessor.from_pretrained(model_path)
    tpl_path = Path("jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")
    if tpl_path.exists():
        processor.chat_template = tpl_path.read_text(encoding="utf-8")
        if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
            processor.tokenizer.chat_template = processor.chat_template
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    model = AutoModelForImageTextToText.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    print(f"[shard {shard_idx}] model loaded in {time.time() - t0:.1f}s", flush=True)

    out_dir = Path("/mnt/motionrig/datasets/motionrig_smpo_v1/shards")
    img_dir = out_dir / f"imgs_{shard_idx:02d}"
    img_dir.mkdir(parents=True, exist_ok=True)
    pairs_out: list[dict[str, Any]] = []

    # Pre-prepare valid items and group by image signature for high-throughput multi-prompt batching!
    prepared: list[dict[str, Any]] = []
    for wi, (source_kind, row) in enumerate(my_items):
        imgs, sys_p, user_txt = _extract_images_and_text(row)
        task = str(row.get("task_type", "video_to_rig_anim"))
        row_id = str(row.get("id", f"{source_kind}_{shard_idx}_{wi}"))

        gt_json_str: str | None = None
        verts = faces = gt_joints = gt_parents = gt_kfs = f_masks = s_masks = None
        expect_loop: bool | None = None
        char_h = REST_HEIGHT

        if source_kind == "pih3":
            meta = json.loads(row["eval_meta"]) if isinstance(row.get("eval_meta"), str) else (row.get("eval_meta") or {})
            verts = np.asarray(meta["vertices"], dtype=np.float64)
            faces = np.asarray(meta["faces"], dtype=np.int64)
            gt_joints = np.asarray(meta["gt_rest_joints"], dtype=np.float64)
            gt_parents = np.asarray(meta["gt_parents"], dtype=np.int64)
            f_masks = [_decode_mask_b64(m) for m in meta["gt_front_masks_b64"]]
            s_masks = [_decode_mask_b64(m) for m in meta["gt_side_masks_b64"]]
            expect_loop = meta.get("expect_loop")
            char_h = float(meta.get("char_height_box", REST_HEIGHT))
        else:
            conv = json.loads(row["prompt"]) if isinstance(row["prompt"], str) else row["prompt"]
            for m in conv:
                if m.get("role") == "assistant" and isinstance(m.get("content"), str):
                    gt_json_str = m["content"]
            ch = char_lookup.get(str(row.get("char_uuid", "")))
            if ch is None or gt_json_str is None:
                continue
            verts = ch["vertices"].astype(np.float64)
            faces = ch["faces"].astype(np.int64)
            if len(faces) > 3500:
                faces = faces[:: max(1, len(faces) // 3500)]
            gt_pred = parse_prediction(gt_json_str)
            if gt_pred.parse_error is not None:
                continue
            gt_joints = gt_pred.rest_positions
            gt_parents = gt_pred.parents
            gt_kfs = gt_pred.keyframe_positions
            expect_loop = gt_pred.motion.loop if gt_pred.motion is not None else None
            char_h = float(ch.get("char_height_box", REST_HEIGHT))
            if task == "video_to_rig_anim" and gt_kfs is not None:
                f_masks, s_masks = _render_gt_masks(verts, faces, gt_joints, gt_parents, gt_kfs, size=96)

        prepared.append({
            "wi": wi,
            "source_kind": source_kind,
            "row": row,
            "row_id": row_id,
            "task": task,
            "imgs": imgs,
            "sig": (len(imgs), tuple(im.size for im in imgs)),
            "sys_p": sys_p,
            "user_txt": user_txt,
            "prompt_str": _build_prompt_str(processor, len(imgs), sys_p, user_txt),
            "gt_json_str": gt_json_str,
            "verts": verts,
            "faces": faces,
            "gt_joints": gt_joints,
            "gt_parents": gt_parents,
            "gt_kfs": gt_kfs,
            "f_masks": f_masks,
            "s_masks": s_masks,
            "expect_loop": expect_loop,
            "char_h": char_h,
        })

    groups: dict[tuple[int, tuple[tuple[int, int], ...]], list[dict[str, Any]]] = {}
    for item in prepared:
        groups.setdefault(item["sig"], []).append(item)

    processed_n = 0
    for sig, group_items in groups.items():
        for start in range(0, len(group_items), max(1, batch_prompts)):
            chunk = group_items[start : start + max(1, batch_prompts)]
            batch_texts: list[str] = []
            batch_imgs: list[list[Image.Image]] = []
            for it in chunk:
                for _ in range(k_rollouts):
                    batch_texts.append(it["prompt_str"])
                    batch_imgs.append(it["imgs"])

            torch.manual_seed(90000 + shard_idx * 10000 + processed_n)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(90000 + shard_idx * 10000 + processed_n)

            inputs = processor(
                text=batch_texts,
                images=batch_imgs if sig[0] > 0 else None,
                return_tensors="pt",
                padding=True,
            )
            inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
            prompt_len = inputs["input_ids"].shape[1]
            with torch.inference_mode():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=2600,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.92,
                    pad_token_id=processor.tokenizer.pad_token_id,
                )

            for c_i, it in enumerate(chunk):
                wi = it["wi"]
                source_kind = it["source_kind"]
                row = it["row"]
                row_id = it["row_id"]
                task = it["task"]
                imgs = it["imgs"]
                sys_p = it["sys_p"]
                user_txt = it["user_txt"]
                gt_json_str = it["gt_json_str"]

                candidates: list[dict[str, Any]] = []
                seen_texts: set[str] = set()
                for k_i in range(k_rollouts):
                    seq_idx = c_i * k_rollouts + k_i
                    txt = _decode_muse_answer(processor.tokenizer, out_ids[seq_idx, prompt_len:])
                    if not txt or txt in seen_texts:
                        continue
                    seen_texts.add(txt)
                    pred = parse_prediction(txt)
                    vr = verify_prediction(
                        pred,
                        mesh_vertices=it["verts"],
                        mesh_faces=it["faces"],
                        gt_rest_joints=it["gt_joints"],
                        gt_parents=it["gt_parents"],
                        gt_keyframes=it["gt_kfs"],
                        gt_front_masks=it["f_masks"],
                        gt_side_masks=it["s_masks"],
                        expect_motion=(task != "static_rig"),
                        expect_loop=it["expect_loop"],
                        norm_scale=it["char_h"],
                    )
                    candidates.append({
                        "text": txt,
                        "score": float(vr.composite_score),
                        "valid_json": bool(vr.valid_json),
                        "valid_tree": bool(vr.valid_tree),
                        "silhouette_iou": vr.silhouette_iou_mean,
                        "physics_score": float(vr.physics_score),
                    })

                processed_n += 1
                if not candidates:
                    continue
                candidates.sort(key=lambda c: c["score"], reverse=True)
                best = candidates[0]
                valid_cands = [c for c in candidates if c["valid_json"]]
                worst = valid_cands[-1] if (len(valid_cands) >= 2 and (best["score"] - valid_cands[-1]["score"]) >= min_score_gap) else candidates[-1]

                chosen_txt: str | None = None
                chosen_score = 0.0
                rejected_txt: str | None = None
                rejected_score = 0.0
                pair_kind = "on_policy"

                if best["valid_json"] and best["valid_tree"] and (best["score"] - worst["score"]) >= min_score_gap:
                    chosen_txt = best["text"]
                    chosen_score = best["score"]
                    rejected_txt = worst["text"]
                    rejected_score = worst["score"]
                    if gt_json_str is not None and best["score"] < gt_fallback_threshold:
                        chosen_txt = gt_json_str
                        chosen_score = 98.0
                        rejected_txt = best["text"]
                        rejected_score = best["score"]
                        pair_kind = "gt_vs_on_policy"
                elif gt_json_str is not None and (98.0 - worst["score"]) >= min_score_gap:
                    chosen_txt = gt_json_str
                    chosen_score = 98.0
                    rejected_txt = worst["text"]
                    rejected_score = worst["score"]
                    pair_kind = "gt_vs_hard_neg"

                if chosen_txt is None or rejected_txt is None or chosen_txt == rejected_txt:
                    continue

                saved_img_paths: list[str] = []
                for im_i, im in enumerate(imgs):
                    ip = img_dir / f"{wi:04d}_{im_i}.png"
                    im.save(ip, format="PNG", optimize=True)
                    saved_img_paths.append(str(ip))

                gap = float(chosen_score - rejected_score)
                pairs_out.append({
                    "id": f"smpo_{row_id}",
                    "source_kind": source_kind,
                    "pair_kind": pair_kind,
                    "task_type": task,
                    "char_uuid": str(row.get("char_uuid", "")),
                    "chosen_score": round(chosen_score, 2),
                    "rejected_score": round(rejected_score, 2),
                    "score_gap": round(gap, 2),
                    "images": saved_img_paths,
                    "prompt": _build_smpo_prompt_messages(len(saved_img_paths), sys_p, user_txt),
                    "chosen": [{"role": "assistant", "content": [{"type": "text", "text": chosen_txt}]}],
                    "rejected": [{"role": "assistant", "content": [{"type": "text", "text": rejected_txt}]}],
                })

            print(
                f"[shard {shard_idx}] {processed_n}/{len(prepared)} prompts -> {len(pairs_out)} pairs ({time.time() - t0:.1f}s)",
                flush=True,
            )

    shard_file = out_dir / f"pairs_{shard_idx:02d}.jsonl"
    shard_file.write_text("\n".join(json.dumps(p) for p in pairs_out) + ("\n" if pairs_out else ""))
    vol.commit()
    return {
        "shard_idx": shard_idx,
        "prompts_processed": len(my_items),
        "pairs_created": len(pairs_out),
        "elapsed_s": round(time.time() - t0, 1),
    }


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    timeout=1800,
    volumes={"/mnt/motionrig": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def merge_smpo_dataset(hf_repo_id: str = "janekm/motionrig-smpo-v1") -> dict[str, Any]:
    """Merge SMPO shards into Halo's exact verified VLM SMPO Arrow schema and push privately to HF."""
    from datasets import Dataset, DatasetDict, Features, Image as HFImage, Sequence, Value

    base = Path("/mnt/motionrig/datasets/motionrig_smpo_v1")
    shard_files = sorted((base / "shards").glob("pairs_*.jsonl"))
    all_rows = []
    by_source: dict[str, int] = {}
    by_task: dict[str, int] = {}
    by_kind: dict[str, int] = {}
    for sf in shard_files:
        for line in sf.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            all_rows.append(r)
            by_source[r["source_kind"]] = by_source.get(r["source_kind"], 0) + 1
            by_task[r["task_type"]] = by_task.get(r["task_type"], 0) + 1
            by_kind[r["pair_kind"]] = by_kind.get(r["pair_kind"], 0) + 1

    if not all_rows:
        raise RuntimeError("No SMPO preference pairs produced!")

    # Use Dataset.from_list + cast_column (matches Halo's tests/common/datasets.py VLM SMPO format)
    # and explicitly cast prompt/chosen/rejected to List({"role": string, "content": List({"type": string, "text": string})}).
    from datasets import List as HFList

    msg_feat = HFList({
        "role": Value("string"),
        "content": HFList({"type": Value("string"), "text": Value("string")}),
    })
    feats = Features({
        "id": Value("string"),
        "source_kind": Value("string"),
        "pair_kind": Value("string"),
        "task_type": Value("string"),
        "char_uuid": Value("string"),
        "chosen_score": Value("float32"),
        "rejected_score": Value("float32"),
        "score_gap": Value("float32"),
        "images": Sequence(HFImage()),
        "prompt": msg_feat,
        "chosen": msg_feat,
        "rejected": msg_feat,
    })
    ds = Dataset.from_list(all_rows, features=feats)
    print("SMPO_FEATURES:", ds.features, flush=True)
    dd = DatasetDict({"train": ds})
    arrow_dir = base / "hf_arrow"
    dd.save_to_disk(str(arrow_dir))

    if hf_repo_id:
        dd.push_to_hub(hf_repo_id, private=True)
    vol.commit()

    summary = {
        "total_pairs": len(all_rows),
        "by_source": by_source,
        "by_task": by_task,
        "by_kind": by_kind,
        "mean_chosen_score": round(sum(r["chosen_score"] for r in all_rows) / len(all_rows), 2),
        "mean_rejected_score": round(sum(r["rejected_score"] for r in all_rows) / len(all_rows), 2),
        "mean_score_gap": round(sum(r["score_gap"] for r in all_rows) / len(all_rows), 2),
        "arrow_dir": str(arrow_dir),
        "hf_repo_id": hf_repo_id,
    }
    print("SMPO_DATASET_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main(
    model_path: str = "/mnt/motionrig/checkpoints/sft_glimmer_v1_schema_merged",
    num_shards: int = 2,
    max_synth_prompts: int = 280,
    k_rollouts: int = 4,
    batch_prompts: int = 4,
    temperature: float = 0.8,
    hf_repo_id: str = "janekm/motionrig-smpo-v1",
    merge_only: bool = False,
) -> None:
    if not merge_only:
        print(f"Sampling SMPO pairs across {num_shards} parallel B200 workers (k={k_rollouts}, batch_prompts={batch_prompts})...", flush=True)
        results = list(
            sample_smpo_shard.map(
                range(num_shards),
                kwargs=dict(
                    num_shards=num_shards,
                    model_path=model_path,
                    max_synth_prompts=max_synth_prompts,
                    k_rollouts=k_rollouts,
                    batch_prompts=batch_prompts,
                    temperature=temperature,
                ),
            )
        )
        print("SHARD_RESULTS:", json.dumps(results, indent=2), flush=True)
    summary = merge_smpo_dataset.remote(hf_repo_id=hf_repo_id)
    print("SMPO_BUILD_DONE:", json.dumps(summary, indent=2), flush=True)
