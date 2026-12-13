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
    --batch-size 8 \
    --out /tmp/eval_base.json
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset, load_from_disk
from peft import PeftModel
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from projects.motionrig.schema import REST_HEIGHT, SYSTEM_PROMPT, parse_prediction
from projects.motionrig.verifier import verify_prediction

logger = logging.getLogger(__name__)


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
        revision = "64902739cb6754f90d595e66f22e01d0d0ed216e" if dataset_arg == "janekm/motionrig-video-eval-v2" else None
        ds = load_dataset(dataset_arg, split=split, revision=revision)
        rows = [ds[i] for i in range(len(ds))]
    if max_samples is not None and max_samples > 0:
        rows = rows[:max_samples]
    return rows


def _extract_images_and_text(row: dict[str, Any]) -> tuple[list[Image.Image], str, str]:
    """Extract (PIL images, system_text, user_text) from a Halo VLM eval row."""
    imgs: list[Image.Image] = []
    texts: list[str] = []
    sys_texts: list[str] = []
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
            role = msg.get("role")
            content = msg.get("content")
            if role == "system":
                if isinstance(content, str):
                    sys_texts.append(content)
                elif isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text" and part.get("text"):
                            sys_texts.append(str(part["text"]))
                continue
            if role != "user":
                continue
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
    sys_prompt = "\n".join(sys_texts).strip() if sys_texts else SYSTEM_PROMPT
    if "reasoning strength" not in sys_prompt.lower():
        sys_prompt = f"{sys_prompt}\n\nReasoning strength: none."
    return imgs, sys_prompt, "\n".join(texts).strip()


def _decode_muse_answer(tokenizer: Any, token_ids: torch.Tensor) -> str:
    """Decode Muse-Glimmer tokens, preferring the final `to=user<|message|>` segment when present."""
    raw_special = tokenizer.decode(token_ids, skip_special_tokens=False)
    marker = "to=user<|message|>"
    ans = raw_special.rsplit(marker, 1)[-1]
    for stop in ("<|eot|>", "<|eom|>", "<|endoftext|>", tokenizer.eos_token or ""):
        if stop and stop in ans:
            ans = ans.split(stop, 1)[0]
    return ans.strip()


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
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(model_id, **model_kwargs)
    if adapter_path:
        adapter_revision = "2570615bdd76ad190d9835e8bc1c824e6b3f7ed5" if adapter_path == "janekm/motionrig-glimmer-30b-sft" else None
        model = PeftModel.from_pretrained(model, adapter_path, revision=adapter_revision)
    model.eval()
    return model, processor


def _build_prompt_str(processor: Any, num_images: int, sys_prompt: str, user_text: str) -> str:
    content: list[dict[str, Any]] = [{"type": "image"} for _ in range(num_images)]
    content.append({"type": "text", "text": user_text})
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": content},
    ]
    prompt_str = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="none",
    )
    # Route directly into Muse-Glimmer's user-facing answer channel (matching SFT/SMPO assistant turns)
    # so Base Muse-Glimmer-30B does not exhaust max_new_tokens inside `to=self` before emitting JSON.
    if prompt_str.endswith("<|start|>assistant"):
        prompt_str += " to=user<|message|>"
    return prompt_str


def _generate_batch(
    model: Any,
    processor: Any,
    batch_items: list[tuple[list[Image.Image], str, str]],
    seed: int,
    max_new_tokens: int,
    temperature: float,
) -> list[str]:
    """Generate a batch of VLM completions with left padding; falls back to single-item on processor error."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    prompt_strs = [
        _build_prompt_str(processor, len(imgs), sys_p, u_txt)
        for imgs, sys_p, u_txt in batch_items
    ]
    has_images = any(len(imgs) > 0 for imgs, _, _ in batch_items)
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0.0,
        "pad_token_id": processor.tokenizer.pad_token_id,
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.9

    def _run_items(items: list[tuple[list[Image.Image], str, str]], prompts: list[str]) -> list[str]:
        if has_images:
            # HF transformers v5 accepts nested list-of-lists or flat images matching placeholder counts.
            nested_imgs = [imgs for imgs, _, _ in items]
            inputs = processor(text=prompts, images=nested_imgs, return_tensors="pt", padding=True)
        else:
            inputs = processor(text=prompts, return_tensors="pt", padding=True)
        inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        prompt_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            out_ids = model.generate(**inputs, **gen_kwargs)
        return [
            _decode_muse_answer(processor.tokenizer, out_ids[i, prompt_len:])
            for i in range(len(items))
        ]

    if len(batch_items) == 1:
        return _run_items(batch_items, prompt_strs)

    try:
        return _run_items(batch_items, prompt_strs)
    except Exception as e:
        logger.info(f"  [batch fallback to bs=1 due to {type(e).__name__}: {str(e)[:120]}]")
        outs: list[str] = []
        for idx, (item, pstr) in enumerate(zip(batch_items, prompt_strs, strict=True)):
            torch.manual_seed(seed + idx)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + idx)
            outs.extend(_run_items([item], [pstr]))
        return outs


def evaluate_rows(
    model: Any,
    processor: Any,
    rows: list[dict[str, Any]],
    seeds: list[int],
    max_new_tokens: int = 1600,
    temperature: float = 0.2,
    batch_size: int = 8,
    save_preds_path: str | None = None,
    out_path: str | None = None,
) -> dict[str, Any]:
    per_seed_summary: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []
    saved_preds: list[dict[str, Any]] = []

    # Pre-extract images/prompts once across all seeds
    extracted = [_extract_images_and_text(r) for r in rows]

    for seed in seeds:
        t0 = time.time()
        seed_scores: list[float] = []
        by_task: dict[str, list[dict[str, Any]]] = {}

        # Group indices by (num_images, image_shapes) so every batch has uniform vision tensor geometry
        groups: dict[tuple[int, tuple[tuple[int, int], ...]], list[int]] = {}
        for idx, (imgs, _, _) in enumerate(extracted):
            sig = (len(imgs), tuple(im.size for im in imgs))
            groups.setdefault(sig, []).append(idx)

        raw_outputs: dict[int, str] = {}
        done = 0
        for idxs in groups.values():
            for start in range(0, len(idxs), max(1, batch_size)):
                chunk = idxs[start : start + max(1, batch_size)]
                batch_items = [extracted[i] for i in chunk]
                outs = _generate_batch(
                    model,
                    processor,
                    batch_items,
                    seed=seed * 10000 + chunk[0],
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                )
                for i, txt in zip(chunk, outs, strict=True):
                    raw_outputs[i] = txt
                done += len(chunk)
                logger.info(
                    f"  [seed {seed}] generated {done}/{len(rows)} ({time.time() - t0:.1f}s)",
                )

        for idx, row in enumerate(rows):
            task = str(row.get("task_type", "video_to_rig_anim"))
            meta = row.get("eval_meta")
            if isinstance(meta, str):
                meta = json.loads(meta)
            meta = meta or {}

            raw_out = raw_outputs[idx]
            pred = parse_prediction(raw_out)

            verts = np.asarray(meta["vertices"], dtype=np.float64) if meta.get("vertices") is not None else None
            faces = np.asarray(meta["faces"], dtype=np.int64) if meta.get("faces") is not None else None
            gt_joints = np.asarray(meta["gt_rest_joints"], dtype=np.float64) if meta.get("gt_rest_joints") is not None else None
            gt_parents = np.asarray(meta["gt_parents"], dtype=np.int64) if meta.get("gt_parents") is not None else None
            gt_kfs = np.asarray(meta["gt_keyframes"], dtype=np.float64) if meta.get("gt_keyframes") is not None else None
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
            if save_preds_path:
                saved_preds.append({
                    "seed": seed,
                    "id": row.get("id", str(idx)),
                    "char_uuid": row.get("char_uuid", ""),
                    "task_type": task,
                    "caption": row.get("caption", ""),
                    "composite_score": vr.composite_score,
                    "parse_error": pred.parse_error,
                    "raw_output": raw_out,
                })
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
        logger.info(
            f"  [seed {seed}] DONE composite={per_seed_summary[-1]['composite_score']:.2f} "
            f"elapsed={per_seed_summary[-1]['elapsed_s']}s",
        )
        # Incrementally flush after each seed so completed seeds are never lost
        if out_path:
            _op = Path(out_path)
            _op.parent.mkdir(parents=True, exist_ok=True)
            _hs = [s["composite_score"] for s in per_seed_summary]
            _op.write_text(json.dumps({
                "headline_composite_mean": float(np.mean(_hs)),
                "headline_composite_std": float(np.std(_hs)),
                "num_rows": len(rows),
                "seeds": [s["seed"] for s in per_seed_summary],
                "per_seed": per_seed_summary,
                "records": all_records,
            }, indent=2))
        if save_preds_path and saved_preds:
            _pp = Path(save_preds_path)
            _pp.parent.mkdir(parents=True, exist_ok=True)
            with open(_pp, "w", encoding="utf-8") as f:
                for item in saved_preds:
                    f.write(json.dumps(item) + "\n")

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
    ap.add_argument("--max-new-tokens", type=int, default=2600)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--save-preds", default=None, help="Optional JSONL path to save predictions from all seeds")
    ap.add_argument("--out", default="/tmp/motionrig_eval.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    rows = _load_eval_rows(args.dataset, args.split, args.max_samples)
    model, processor = _load_model_and_processor(args.model, args.adapter, args.revision, args.chat_template)
    summary = evaluate_rows(
        model, processor, rows,
        seeds=args.seeds,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        batch_size=args.batch_size,
        save_preds_path=args.save_preds,
        out_path=args.out,
    )
    summary["model"] = args.model
    summary["adapter"] = args.adapter
    summary["dataset"] = args.dataset
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))

    # Compact machine-readable summary line (without raw records)
    compact = {k: v for k, v in summary.items() if k != "records"}
    logger.info("MOTIONRIG_EVAL_SUMMARY: %s", json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
