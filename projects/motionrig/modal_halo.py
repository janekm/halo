"""Modal launcher for Halo Competition (ft-meta: meta-models/Muse-Glimmer-30B).

Overlays our local competition-branch Halo checkout (halo/, scripts/, jinja-templates/, examples/,
projects/) onto /workspace inside public.ecr.aws/whitecircle/halo:blackwell-1.3.0 so that
Muse Glimmer support (added Dec 2 on the competition branch) runs natively on Modal B200 GPUs.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
import modal

_p = Path(__file__).resolve()
REPO_ROOT = _p.parents[2] if len(_p.parents) > 2 else Path("/workspace")
MODEL_ID = "meta-models/Muse-Glimmer-30B"
MODEL_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"

app = modal.App("halo-motionrig-glimmer")

# Mount only the code directories needed for Halo + projects/motionrig (fast upload, no .git).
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
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "smoke"):
        (Path("/mnt/motionrig") / sub).mkdir(parents=True, exist_ok=True)


@app.function(
    image=image,
    gpu="B200",
    timeout=3600,
    volumes={"/mnt/motionrig": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def smoke_glimmer_vlm() -> dict:
    """Verify frozen image deps, cache Muse-Glimmer-30B, and run a 3-step VLM LoRA SFT + inference smoke."""
    import importlib
    import torch
    from PIL import Image

    _ensure_dirs()
    os.chdir("/workspace")

    # 1. Verify preinstalled packages in Halo's frozen container (for zero-install eval_command)
    pkgs = {}
    for mod in ("torch", "torchvision", "numpy", "scipy", "PIL", "datasets", "transformers", "peft", "trl", "cv2", "trimesh"):
        try:
            m = importlib.import_module(mod)
            pkgs[mod] = getattr(m, "__version__", "installed")
        except Exception as e:
            pkgs[mod] = f"MISSING ({type(e).__name__})"
    print("CONTAINER_PKGS:", json.dumps(pkgs, indent=2))
    print("GPU:", torch.cuda.get_device_name(0), "VRAM_GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))

    # 2. Create a tiny 8-row 2-image VLM dataset to smoke-test Halo VLM SFT on Muse-Glimmer-30B
    smoke_dir = Path("/mnt/motionrig/smoke/vlm_test")
    img_dir = smoke_dir / "imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    colors = [(220, 40, 40), (40, 200, 40), (40, 80, 230), (230, 200, 40)]
    for i in range(8):
        c1 = colors[i % len(colors)]
        c2 = colors[(i + 1) % len(colors)]
        p1 = img_dir / f"a_{i}.png"
        p2 = img_dir / f"b_{i}.png"
        Image.new("RGB", (256, 256), c1).save(p1)
        Image.new("RGB", (256, 256), c2).save(p2)
        rows.append({
            "prompt": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": str(p1)},
                        {"type": "image", "image": str(p2)},
                        {"type": "text", "text": "Return JSON with key rig_ok=true."},
                    ],
                },
                {
                    "role": "assistant",
                    "content": '{"rig_ok": true}',
                },
            ]
        })
    ds_path = smoke_dir / "train.jsonl"
    ds_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    # 3. Write minimal Muse-Glimmer-30B LoRA VLM SFT YAML config (3 steps)
    cfg_path = smoke_dir / "sft_smoke.yaml"
    out_dir = Path("/mnt/motionrig/checkpoints/smoke_glimmer_vlm")
    cfg_path.write_text(f"""
model_name_or_path: {MODEL_ID}
model_revision: {MODEL_REV}
use_liger_kernel: false
dataset:
  - {ds_path}
conversation_field: prompt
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

    proc = subprocess.run(
        ["python", "scripts/training/sft.py", str(cfg_path)],
        capture_output=False,
        text=True,
    )
    vol.commit()
    res = {"pkgs": pkgs, "sft_returncode": proc.returncode, "out_exists": out_dir.exists()}
    print("SMOKE_RESULT:", json.dumps(res, indent=2))
    if proc.returncode != 0:
        raise RuntimeError(f"Smoke SFT failed with code {proc.returncode}")
    return res


@app.local_entrypoint()
def main() -> None:
    smoke_glimmer_vlm.remote()
