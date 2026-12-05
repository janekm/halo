"""Modal launcher for Halo Competition (ft-meta: meta-models/Muse-Glimmer-30B).

Overlays our local competition-branch Halo checkout (halo/, scripts/, jinja-templates/, examples/,
projects/) onto /workspace inside public.ecr.aws/whitecircle/halo:blackwell-1.3.0 so that
Muse Glimmer support (added Dec 2 on the competition branch) runs natively on Modal B200 GPUs.

Modes (via `--mode`):
  - smoke:       3-step VLM LoRA SFT smoke test
  - patch_ds:    align SYSTEM_PROMPT ("Reasoning strength: none.") + measure token-length percentiles
  - eval:        run projects/motionrig/eval_motionrig.py on 1x B200
  - sft:         run scripts/training/sft.py on 2x B200 (or 1x B200 via --gpus 1)
  - merge:       merge LoRA adapter into base Muse-Glimmer-30B bf16 checkpoint (+ optional HF upload)
  - smpo:        run scripts/training/preference/smpo.py on 2x B200 (or 1x B200 via --gpus 1)
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import modal

_p = Path(__file__).resolve()
REPO_ROOT = _p.parents[2] if len(_p.parents) > 2 else Path("/workspace")
MODEL_ID = "meta-models/Muse-Glimmer-30B"
MODEL_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"

app = modal.App("halo-motionrig-glimmer")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({
        "PYTHONPATH": "/workspace",
        "HALO_IN_CONTAINER": "1",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/mnt/motionrig/hf",
        "HF_DATASETS_CACHE": "/mnt/motionrig/hf/datasets",
        "TMPDIR": "/mnt/motionrig/tmp",
        "HALO_DATA_ROOT": "/mnt/motionrig",
    })
)
if modal.is_local():
    image = (
        image
        .add_local_dir(str(REPO_ROOT / "halo"), remote_path="/workspace/halo")
        .add_local_dir(str(REPO_ROOT / "scripts"), remote_path="/workspace/scripts")
        .add_local_dir(str(REPO_ROOT / "jinja-templates"), remote_path="/workspace/jinja-templates")
        .add_local_dir(str(REPO_ROOT / "examples"), remote_path="/workspace/examples")
        .add_local_dir(str(REPO_ROOT / "projects"), remote_path="/workspace/projects")
    )

vol = modal.Volume.from_name("halo-motionrig", create_if_missing=True, version=2)


def _ensure_dirs() -> None:
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "smoke", "evals", "logs"):
        (Path("/mnt/motionrig") / sub).mkdir(parents=True, exist_ok=True)


@app.function(
    image=image,
    gpu="B200",
    timeout=3600,
    volumes={"/mnt/motionrig": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def smoke_glimmer_vlm() -> dict[str, Any]:
    """Verify frozen image deps, cache Muse-Glimmer-30B, and run a 3-step VLM LoRA SFT smoke."""
    import importlib
    import torch
    from PIL import Image
    from datasets import Dataset, Features, Image as HFImage, Sequence, Value

    _ensure_dirs()
    os.chdir("/workspace")

    pkgs = {}
    for mod in ("torch", "torchvision", "numpy", "scipy", "PIL", "datasets", "transformers", "peft", "trl", "cv2", "trimesh"):
        try:
            m = importlib.import_module(mod)
            pkgs[mod] = str(getattr(m, "__version__", "installed"))
        except Exception as e:
            pkgs[mod] = f"MISSING ({type(e).__name__})"
    print("CONTAINER_PKGS:", json.dumps(pkgs, indent=2))
    print("GPU:", torch.cuda.get_device_name(0), "VRAM_GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))

    smoke_dir = Path("/mnt/motionrig/smoke/vlm_test_v2")
    img_dir = smoke_dir / "imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    cols: dict[str, list] = {"images": [], "prompt": []}
    colors = [(220, 40, 40), (40, 200, 40), (40, 80, 230), (230, 200, 40)]
    for i in range(8):
        p1 = img_dir / f"a_{i}.png"
        p2 = img_dir / f"b_{i}.png"
        Image.new("RGB", (256, 256), colors[i % len(colors)]).save(p1)
        Image.new("RGB", (256, 256), colors[(i + 1) % len(colors)]).save(p2)
        msgs = [
            {"role": "system", "content": "Return valid JSON only.\n\nReasoning strength: none."},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "image"},
                    {"type": "text", "text": "Return JSON with key rig_ok=true."},
                ],
            },
            {"role": "assistant", "content": '{"rig_ok": true}'},
        ]
        cols["images"].append([str(p1), str(p2)])
        cols["prompt"].append(json.dumps(msgs))
    ds_arrow = Dataset.from_dict(
        cols,
        features=Features({"images": Sequence(HFImage()), "prompt": Value("string")}),
    )
    ds_path = smoke_dir / "arrow_ds"
    ds_arrow.save_to_disk(str(ds_path))

    cfg_path = smoke_dir / "sft_smoke.yaml"
    out_dir = Path("/mnt/motionrig/checkpoints/smoke_glimmer_vlm")
    cfg_path.write_text(f"""
model_name_or_path: {MODEL_ID}
model_revision: {MODEL_REV}
use_liger_kernel: false
dataset: {ds_path}
conversation_field: prompt
images_field: images
use_peft: true
lora_r: 16
lora_alpha: 32
lora_target_modules: '.*language_model\\.layers\\.\\d+\\.(self_attn\\.(original_attention\\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\\.(gate_proj|up_proj|down_proj))'
per_device_train_batch_size: 1
gradient_accumulation_steps: 2
max_steps: 3
max_length: 2048
packing: false
gradient_checkpointing_kwargs:
  use_reentrant: false
learning_rate: 1.0e-04
lr_scheduler_type: cosine
warmup_steps: 1
output_dir: {out_dir}
save_strategy: steps
save_steps: 3
save_only_model: true
logging_steps: 1
logging_first_step: true
report_to: none
dataloader_num_workers: 2
chat_template: jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja
force_chat_template: true
assistant_message_template: "<|start|>assistant"
""".strip() + "\n")

    proc = subprocess.run(["python", "scripts/training/sft.py", str(cfg_path)], text=True)
    vol.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"Smoke SFT failed with code {proc.returncode}")
    return {"pkgs": pkgs, "sft_returncode": int(proc.returncode), "out_exists": bool(out_dir.exists())}


@app.function(
    image=image,
    cpu=8,
    memory=24576,
    timeout=1800,
    volumes={"/mnt/motionrig": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def patch_dataset_system_prompt(
    dataset_dir: str = "/mnt/motionrig/datasets/motionrig_v1/hf_arrow",
    hf_repo_id: str = "janekm/motionrig-v1",
) -> dict[str, Any]:
    """Ensure every row's system prompt carries `Reasoning strength: none.` and measure token lengths."""
    import shutil
    import numpy as np
    from datasets import DatasetDict, load_from_disk
    from transformers import AutoProcessor
    from projects.motionrig.schema import SYSTEM_PROMPT

    _ensure_dirs()
    os.chdir("/workspace")
    ds = load_from_disk(dataset_dir)

    def _patch(row: dict[str, Any]) -> dict[str, Any]:
        msgs = json.loads(row["prompt"])
        for m in msgs:
            if m.get("role") == "system":
                m["content"] = SYSTEM_PROMPT
        return {"prompt": json.dumps(msgs)}

    patched = DatasetDict({
        split: ds[split].map(_patch, num_proc=4, desc=f"Patching {split} system prompt")
        for split in ds.keys()
    }) if hasattr(ds, "keys") else ds.map(_patch, num_proc=4, desc="Patching single split system prompt")

    # Also patch pi-H3 train/test Arrow datasets if present on volume so all prompts stay 100% aligned!
    pih3_patched = {}
    for sp_name in ("test", "train"):
        p_dir = Path(f"/mnt/motionrig/pih3_videos/{sp_name}/hf_arrow")
        if p_dir.exists() and str(p_dir) != str(dataset_dir):
            p_ds = load_from_disk(str(p_dir))
            p_new = p_ds.map(_patch, num_proc=2, desc=f"Patching pi-H3 {sp_name}")
            p_tmp = Path(str(p_dir) + "_patched_tmp")
            if p_tmp.exists():
                shutil.rmtree(p_tmp)
            p_new.save_to_disk(str(p_tmp))
            shutil.rmtree(p_dir)
            p_tmp.rename(p_dir)
            pih3_patched[sp_name] = int(len(p_new))

    # Inspect token lengths (including expanded image patch tokens!) on a 64-row sample
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
    processor.chat_template = Path("jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja").read_text()
    tok_lens = []
    train_view = patched["train"] if hasattr(patched, "keys") else patched
    sample_n = min(64, len(train_view))
    for i in range(sample_n):
        row = train_view[i]
        msgs = json.loads(row["prompt"])
        txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        imgs = list(row["images"])
        inp = processor(text=[txt], images=imgs if imgs else None, return_tensors="pt")
        tok_lens.append(int(inp["input_ids"].shape[1]))

    tmp_dir = Path(dataset_dir + "_patched_tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    patched.save_to_disk(str(tmp_dir))
    shutil.rmtree(dataset_dir)
    tmp_dir.rename(dataset_dir)

    if hf_repo_id:
        patched.push_to_hub(hf_repo_id, private=True)
    vol.commit()

    stats = {
        "train_rows": int(len(patched["train"])) if hasattr(patched, "keys") and "train" in patched else int(len(patched)),
        "test_rows": int(len(patched["test"])) if hasattr(patched, "keys") and "test" in patched else 0,
        "pih3_patched": pih3_patched,
        "sample_token_len_min": int(min(tok_lens)),
        "sample_token_len_p50": int(np.percentile(tok_lens, 50)),
        "sample_token_len_p95": int(np.percentile(tok_lens, 95)),
        "sample_token_len_max": int(max(tok_lens)),
        "over_6144_count": int(sum(1 for x in tok_lens if x > 6144)),
    }
    print("PATCH_AND_LEN_STATS:", json.dumps(stats, indent=2), flush=True)
    return stats


@app.function(
    image=image,
    gpu="B200",
    timeout=7200,
    volumes={"/mnt/motionrig": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_eval(
    run_name: str,
    model: str = MODEL_ID,
    adapter: str | None = None,
    revision: str = MODEL_REV,
    dataset: str = "/mnt/motionrig/datasets/motionrig_v1/hf_arrow",
    split: str = "test",
    seeds: str = "42,43,44",
    max_samples: int = 0,
    batch_size: int = 8,
    max_new_tokens: int = 2600,
    temperature: float = 0.2,
) -> dict[str, Any]:
    """Run projects/motionrig/eval_motionrig.py on Modal B200 and persist JSON + preds to Volume."""
    _ensure_dirs()
    os.chdir("/workspace")
    out_json = f"/mnt/motionrig/evals/{run_name}.json"
    preds_jsonl = f"/mnt/motionrig/evals/{run_name}_preds.jsonl"
    seed_list = [s.strip() for s in seeds.split(",") if s.strip()]

    cmd = [
        "python", "projects/motionrig/eval_motionrig.py",
        "--model", model,
        "--revision", revision,
        "--dataset", dataset,
        "--split", split,
        "--batch-size", str(batch_size),
        "--max-new-tokens", str(max_new_tokens),
        "--temperature", str(temperature),
        "--save-preds", preds_jsonl,
        "--out", out_json,
        "--seeds", *seed_list,
    ]
    if adapter:
        cmd.extend(["--adapter", adapter])
    if max_samples > 0:
        cmd.extend(["--max-samples", str(max_samples)])

    print("EVAL_CMD:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, text=True)
    vol.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"Eval failed with code {proc.returncode}")
    summary = json.loads(Path(out_json).read_text())
    return {k: v for k, v in summary.items() if k != "records"}


@app.function(
    image=image,
    gpu="B200",
    timeout=3600,
    volumes={"/mnt/motionrig": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_refine_eval(
    run_name: str,
    pass1_preds: str,
    model: str = MODEL_ID,
    adapter: str | None = None,
    revision: str = MODEL_REV,
    dataset: str = "/mnt/motionrig/datasets/motionrig_v1/hf_arrow",
    split: str = "test",
    batch_size: int = 12,
) -> dict[str, Any]:
    """Run closed-loop 1-step visual self-refinement on Pass-1 predictions."""
    _ensure_dirs()
    os.chdir("/workspace")
    out_json = f"/mnt/motionrig/evals/{run_name}.json"
    preds_jsonl = f"/mnt/motionrig/evals/{run_name}_preds.jsonl"
    cmd = [
        "python", "projects/motionrig/eval_refine_loop.py",
        "--model", model,
        "--revision", revision,
        "--dataset", dataset,
        "--split", split,
        "--pass1-preds", pass1_preds,
        "--batch-size", str(batch_size),
        "--save-preds", preds_jsonl,
        "--out", out_json,
    ]
    if adapter:
        cmd.extend(["--adapter", adapter])
    print("REFINE_EVAL_CMD:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, text=True)
    vol.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"Refine eval failed with code {proc.returncode}")
    summary = json.loads(Path(out_json).read_text())
    return {k: v for k, v in summary.items() if k != "records"}


def _run_halo_script(script_rel: str, config_rel: str, nproc: int, extra_args: list[str], log_name: str) -> dict[str, Any]:
    _ensure_dirs()
    os.chdir("/workspace")
    log_path = Path(f"/mnt/motionrig/logs/{log_name}.log")
    if nproc > 1:
        cmd = ["torchrun", f"--nproc_per_node={nproc}", script_rel, config_rel, *extra_args]
    else:
        cmd = ["python", script_rel, config_rel, *extra_args]
    print("TRAIN_CMD:", " ".join(cmd), flush=True)
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            lf.write(line)
        rc = proc.wait()
    vol.commit()
    if rc != 0:
        raise RuntimeError(f"Training script {script_rel} failed with code {rc}")
    return {"returncode": int(rc), "log_path": str(log_path)}


@app.function(
    image=image,
    gpu="B200:2",
    timeout=14400,
    volumes={"/mnt/motionrig": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_sft_2gpu(
    config_rel: str = "projects/motionrig/configs/sft_glimmer_v1.yaml",
    extra_args_json: str = "[]",
    log_name: str = "sft_glimmer_v1",
) -> dict[str, Any]:
    return _run_halo_script("scripts/training/sft.py", config_rel, 2, json.loads(extra_args_json), log_name)


@app.function(
    image=image,
    gpu="B200",
    timeout=14400,
    volumes={"/mnt/motionrig": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_sft_1gpu(
    config_rel: str = "projects/motionrig/configs/sft_glimmer_v1.yaml",
    extra_args_json: str = "[]",
    log_name: str = "sft_glimmer_v1",
) -> dict[str, Any]:
    return _run_halo_script("scripts/training/sft.py", config_rel, 1, json.loads(extra_args_json), log_name)


@app.function(
    image=image,
    gpu="B200:2",
    timeout=14400,
    volumes={"/mnt/motionrig": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_smpo_2gpu(
    config_rel: str = "projects/motionrig/configs/smpo_glimmer_v1.yaml",
    extra_args_json: str = "[]",
    log_name: str = "smpo_glimmer_v1",
) -> dict[str, Any]:
    return _run_halo_script("scripts/training/preference/smpo.py", config_rel, 2, json.loads(extra_args_json), log_name)


@app.function(
    image=image,
    gpu="B200",
    timeout=14400,
    volumes={"/mnt/motionrig": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_smpo_1gpu(
    config_rel: str = "projects/motionrig/configs/smpo_glimmer_v1.yaml",
    extra_args_json: str = "[]",
    log_name: str = "smpo_glimmer_v1",
) -> dict[str, Any]:
    return _run_halo_script("scripts/training/preference/smpo.py", config_rel, 1, json.loads(extra_args_json), log_name)


@app.function(
    image=image,
    gpu="B200",
    timeout=3600,
    volumes={"/mnt/motionrig": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def merge_lora(
    base_model: str = MODEL_ID,
    base_revision: str = MODEL_REV,
    adapter_dir: str = "/mnt/motionrig/checkpoints/sft_glimmer_v1",
    out_dir: str = "/mnt/motionrig/checkpoints/sft_glimmer_v1_merged",
    hf_repo_id: str = "",
) -> dict[str, Any]:
    """Merge a PEFT LoRA adapter into base bf16 Muse-Glimmer-30B and save (+ optional private HF push)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    _ensure_dirs()
    os.chdir("/workspace")
    rev_kwargs = {"revision": base_revision} if (base_revision and not Path(base_model).exists()) else {}
    print(f"Loading base model {base_model}...", flush=True)
    processor = AutoProcessor.from_pretrained(base_model, **rev_kwargs)
    tpl_path = Path("jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")
    if tpl_path.exists():
        processor.chat_template = tpl_path.read_text(encoding="utf-8")
        if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
            processor.tokenizer.chat_template = processor.chat_template

    model = AutoModelForImageTextToText.from_pretrained(base_model, torch_dtype=torch.bfloat16, device_map="auto", **rev_kwargs)
    print(f"Merging LoRA adapter from {adapter_dir}...", flush=True)
    model = PeftModel.from_pretrained(model, adapter_dir)
    merged = model.merge_and_unload()

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_p), safe_serialization=True)
    processor.save_pretrained(str(out_p))
    if tpl_path.exists():
        (out_p / "chat_template.jinja").write_text(tpl_path.read_text(encoding="utf-8"), encoding="utf-8")

    if hf_repo_id:
        print(f"Uploading merged checkpoint to private HF repo {hf_repo_id}...", flush=True)
        merged.push_to_hub(hf_repo_id, private=True)
        processor.push_to_hub(hf_repo_id, private=True)
    vol.commit()
    return {"merged_dir": str(out_p), "hf_repo_id": hf_repo_id}


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    run_name: str = "eval_run",
    model: str = MODEL_ID,
    adapter: str = "",
    dataset: str = "/mnt/motionrig/datasets/motionrig_v1/hf_arrow",
    split: str = "test",
    seeds: str = "42,43,44",
    max_samples: int = 0,
    batch_size: int = 8,
    config: str = "",
    gpus: int = 2,
    extra_args: str = "[]",
    out_dir: str = "",
    hf_repo_id: str = "",
    pass1_preds: str = "",
) -> None:
    if mode == "smoke":
        res = smoke_glimmer_vlm.remote()
    elif mode == "patch_ds":
        res = patch_dataset_system_prompt.remote(dataset_dir=dataset, hf_repo_id=hf_repo_id)
    elif mode == "eval":
        res = run_eval.remote(
            run_name=run_name,
            model=model,
            adapter=adapter or None,
            dataset=dataset,
            split=split,
            seeds=seeds,
            max_samples=max_samples,
            batch_size=batch_size,
        )
    elif mode == "refine_eval":
        res = run_refine_eval.remote(
            run_name=run_name,
            pass1_preds=pass1_preds,
            model=model,
            adapter=adapter or None,
            dataset=dataset,
            split=split,
            batch_size=batch_size,
        )
    elif mode == "sft":
        cfg = config or "projects/motionrig/configs/sft_glimmer_v1.yaml"
        fn = run_sft_2gpu if gpus >= 2 else run_sft_1gpu
        res = fn.remote(config_rel=cfg, extra_args_json=extra_args, log_name=run_name)
    elif mode == "smpo":
        cfg = config or "projects/motionrig/configs/smpo_glimmer_v1.yaml"
        fn = run_smpo_2gpu if gpus >= 2 else run_smpo_1gpu
        res = fn.remote(config_rel=cfg, extra_args_json=extra_args, log_name=run_name)
    elif mode == "merge":
        res = merge_lora.remote(
            base_model=model,
            adapter_dir=adapter,
            out_dir=out_dir,
            hf_repo_id=hf_repo_id,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")
    print("MODAL_HALO_RESULT:", json.dumps(res, indent=2))
