"""Single-command Halo Competition evaluator for MotionRig (ft-meta: meta-models/Muse-Glimmer-30B).

Runs inside Halo's frozen Docker container with ZERO extra pip installs and ZERO API tokens.
Scores a base model or LoRA/merged checkpoint across seeds on the public HuggingFace eval split,
computing exact 3D rig, physics, and multi-view silhouette metrics in pure NumPy/PyTorch.

Usage:
  python projects/motionrig/eval_motionrig.py \
    --model meta-models/Muse-Glimmer-30B \
    --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 \
    --dataset <hf_eval_dataset_or_local_dir> \
    --seeds 42 43 44 \
    --out /tmp/eval_base.json
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset, load_from_disk
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from projects.motionrig.schema import REST_HEIGHT, SYSTEM_PROMPT, parse_prediction
from projects.motionrig.verifier import verify_prediction


def _decode_mask_b64(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(raw)).convert("L")
    return np.asarray(img) > 127


def _load_eval_rows(dataset_arg: str, split: str, max_samples: int | None) -> list[dict[str, Any]]:
    p = Path(dataset_arg)
    if p.exists():
        if p.is_file() and p.suffix == ".jsonl":
            rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        else:
            ds = load_from_disk(str(p))
            if hasattr(ds, "keys") and split in ds:
                ds = ds[split]
            rows = [ds[i] for i in range(len(ds))]
    else:
        ds = load_dataset(dataset_arg, split=split)
        rows = [ds[i] for i in range(len(ds))]
    if max_samples is not None and max_samples > 0:
        rows = rows[:max_samples]
    return rows


def _extract_images_and_text(row: dict[str, Any]) -> tuple[list[Image.Image], str]:
    """Extract PIL images and user prompt text from a Halo VLM eval row."""
    imgs: list[Image.Image] = []
    texts: list[str] = []
    if "images" in row and row["images"]:
        for im in row["images"]:
            if isinstance(im, Image.Image):
                imgs.append(im.convert("RGB"))
            elif isinstance(im, dict) and im.get("bytes"):
                imgs.append(Image.open(io.BytesIO(im["bytes"])).convert("RGB"))
            elif isinstance(im, str):
                imgs.append(Image.open(im).convert("RGB"))
    conv = row.get("prompt") or row.get("messages")
    if isinstance(conv, str):
        conv = json.loads(conv)
    if isinstance(conv, list):
        for msg in conv:
            if msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str):
                texts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    ptype = part.get("type")
                    if ptype == "text" and part.get("text"):
                        texts.append(str(part["text"]))
                    elif ptype == "image" and not imgs:
                        im_val = part.get("image") or part.get("path")
                        if isinstance(im_val, Image.Image):
                            imgs.append(im_val.convert("RGB"))
                        elif isinstance(im_val, str):
                            if im_val.startswith("data:"):
                                b64 = im_val.split(",", 1)[1]
                                imgs.append(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))
                            else:
                                imgs.append(Image.open(im_val).convert("RGB"))
    return imgs, "\n".join(texts).strip()


def _load_model_and_processor(
    model_id: str,
    adapter_path: str | None,
    revision: str | None,
    chat_template_path: str | None,
) -> tuple[Any, Any]:
    proc_kwargs: dict[str, Any] = {}
    model_kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16, "device_map": "auto"}
    if revision and not Path(model_id).exists():
        proc_kwargs["revision"] = revision
        model_kwargs["revision"] = revision
    processor = AutoProcessor.from_pretrained(model_id, **proc_kwargs)
    if chat_template_path and Path(chat_template_path).exists():
        processor.chat_template = Path(chat_template_path).read_text(encoding="utf-8")
        if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
            processor.tokenizer.chat_template = processor.chat_template
    model = AutoModelForImageTextToText.from_pretrained(model_id, **model_kwargs)
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, processor


def _generate_one(
    model: Any,
    processor: Any,
    images: list[Image.Image],
    user_text: str,
    seed: int,
    max_new_tokens: int,
    temperature: float,
) -> str:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    content: list[dict[str, Any]] = [{"type": "image"} for _ in images]
    content.append({"type": "text", "text": user_text})
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]
    prompt_str = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="none",
    )
    inputs = processor(
        text=[prompt_str],
        images=images if images else None,
        return_tensors="pt",
        padding=True,
    )
    inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
    prompt_len = inputs["input_ids"].shape[1]

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0.0,
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.9
    with torch.inference_mode():
        out_ids = model.generate(**inputs, **gen_kwargs)
    gen_tokens = out_ids[0, prompt_len:]
    return processor.tokenizer.decode(gen_tokens, skip_special_tokens=True)


def evaluate_rows(
    model: Any,
    processor: Any,
    rows: list[dict[str, Any]],
    seeds: list[int],
    max_new_tokens: int = 1600,
    temperature: float = 0.2,
) -> dict[str, Any]:
    per_seed_summary: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []

    for seed in seeds:
        t0 = time.time()
        seed_scores: list[float] = []
        by_task: dict[str, list[dict[str, Any]]] = {}

        for idx, row in enumerate(rows):
            task = str(row.get("task_type", "video_to_rig_anim"))
            meta = row.get("eval_meta")
            if isinstance(meta, str):
                meta = json.loads(meta)
            meta = meta or {}

            images, user_text = _extract_images_and_text(row)
            raw_out = _generate_one(
                model, processor, images, user_text,
                seed=seed * 10000 + idx,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
            pred = parse_prediction(raw_out)

            verts = np.asarray(meta["vertices"], dtype=np.float64) if "vertices" in meta else None
            faces = np.asarray(meta["faces"], dtype=np.int64) if "faces" in meta else None
            gt_joints = np.asarray(meta["gt_rest_joints"], dtype=np.float64) if "gt_rest_joints" in meta else None
            gt_parents = np.asarray(meta["gt_parents"], dtype=np.int64) if "gt_parents" in meta else None
            gt_kfs = np.asarray(meta["gt_keyframes"], dtype=np.float64) if "gt_keyframes" in meta else None
            f_masks = [_decode_mask_b64(m) for m in meta["gt_front_masks_b64"]] if meta.get("gt_front_masks_b64") else None
            s_masks = [_decode_mask_b64(m) for m in meta["gt_side_masks_b64"]] if meta.get("gt_side_masks_b64") else None

            vr = verify_prediction(
                pred,
                mesh_vertices=verts,
                mesh_faces=faces,
                gt_rest_joints=gt_joints,
                gt_parents=gt_parents,
                gt_keyframes=gt_kfs,
                gt_front_masks=f_masks,
                gt_side_masks=s_masks,
                expect_motion=(task != "static_rig"),
                expect_loop=meta.get("expect_loop"),
                norm_scale=float(meta.get("char_height_box", REST_HEIGHT)),
            )
            rec = {
                "seed": seed,
                "idx": idx,
                "id": row.get("id", str(idx)),
                "task_type": task,
                "metrics": vr.to_dict(),
                "raw_output_chars": len(raw_out),
            }
            all_records.append(rec)
            seed_scores.append(vr.composite_score)
            by_task.setdefault(task, []).append(vr.to_dict())

        def _mean(dicts: list[dict[str, Any]], key: str) -> float | None:
            vals = [float(d[key]) for d in dicts if d.get(key) is not None]
            return float(np.mean(vals)) if vals else None

        task_agg = {}
        for tname, dlist in by_task.items():
            task_agg[tname] = {
                "n": len(dlist),
                "composite_score": _mean(dlist, "composite_score"),
                "rig_score": _mean(dlist, "rig_score"),
                "motion_score": _mean(dlist, "motion_score"),
                "physics_score": _mean(dlist, "physics_score"),
                "valid_json_rate": float(np.mean([1.0 if d["valid_json"] else 0.0 for d in dlist])),
                "valid_tree_rate": float(np.mean([1.0 if d["valid_tree"] else 0.0 for d in dlist])),
                "cd_j2j": _mean(dlist, "cd_j2j"),
                "cd_b2b": _mean(dlist, "cd_b2b"),
                "motion_mpjpe": _mean(dlist, "motion_mpjpe"),
                "silhouette_iou_mean": _mean(dlist, "silhouette_iou_mean"),
                "floor_penetration_share": _mean(dlist, "floor_penetration_share"),
                "bone_length_drift": _mean(dlist, "bone_length_drift"),
            }
        per_seed_summary.append({
            "seed": seed,
            "composite_score": float(np.mean(seed_scores)) if seed_scores else 0.0,
            "elapsed_s": round(time.time() - t0, 2),
            "by_task": task_agg,
        })

    headline_scores = [s["composite_score"] for s in per_seed_summary]
    return {
        "headline_composite_mean": float(np.mean(headline_scores)) if headline_scores else 0.0,
        "headline_composite_std": float(np.std(headline_scores)) if headline_scores else 0.0,
        "num_rows": len(rows),
        "seeds": seeds,
        "per_seed": per_seed_summary,
        "records": all_records,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate MotionRig VLM on held-out 3D rigging & animation tasks.")
    ap.add_argument("--model", required=True, help="HF repo ID or local path of base/merged model")
    ap.add_argument("--adapter", default=None, help="Optional LoRA adapter HF repo ID or local path")
    ap.add_argument("--revision", default="1297fd7dfeac4598948a5d15886968435c81c2b7")
    ap.add_argument("--chat-template", default="jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")
    ap.add_argument("--dataset", required=True, help="HF dataset ID or local jsonl/disk path")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--max-new-tokens", type=int, default=1600)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--out", default="/tmp/motionrig_eval.json")
    args = ap.parse_args()

    rows = _load_eval_rows(args.dataset, args.split, args.max_samples)
    model, processor = _load_model_and_processor(args.model, args.adapter, args.revision, args.chat_template)
    summary = evaluate_rows(
        model, processor, rows,
        seeds=args.seeds,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )
    summary["model"] = args.model
    summary["adapter"] = args.adapter
    summary["dataset"] = args.dataset
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))

    # Compact machine-readable summary line (without raw records)
    compact = {k: v for k, v in summary.items() if k != "records"}
    print("MOTIONRIG_EVAL_SUMMARY:", json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
