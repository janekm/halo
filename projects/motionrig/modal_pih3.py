"""Generate real dual-view (FRONT | SIDE) character animation videos on Modal B200 using open-source Lakonik/pi-H3.

Uses our pre-pruned Articulation-XL2.0 unseen test characters (plus optional custom characters),
renders a clean synchronized dual-camera start frame (left=FRONT, right=SIDE, 1344x768),
runs 4-step pi-H3 (no VAE decoder, faster than real time on B200!), extracts 6 evenly spaced
keyframes + foreground silhouette masks, and saves them to /mnt/motionrig/pih3_videos/ for:
  1. Stage-2 Halo VLM SMPO (self-supervised 3D silhouette + physics verification on real AI videos!)
  2. Real-video generalization eval & interactive Three.js writeup showcase.
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any

import modal

_p = Path(__file__).resolve()
REPO_ROOT = _p.parents[2] if len(_p.parents) > 2 else Path("/workspace")

app = modal.App("motionrig-pih3-videos")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch>=2.7",
        "torchvision",
        "numpy>=2.0",
        "pillow>=11.0",
        "huggingface_hub>=0.28",
        "accelerate>=1.4",
        "safetensors",
        "einops",
        "av",
        "imageio[ffmpeg]",
        "scipy",
        "git+https://github.com/huggingface/diffusers.git",
        "git+https://github.com/Lakonik/LakonLab.git",
    )
    .env({
        "PYTHONPATH": "/workspace",
        "HF_HOME": "/mnt/motionrig/hf",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
)
if modal.is_local():
    image = image.add_local_dir(str(REPO_ROOT / "projects"), remote_path="/workspace/projects")

vol = modal.Volume.from_name("halo-motionrig", create_if_missing=True, version=2)

DUAL_PANEL_PROMPTS = [
    ("walk_steady", "The character walks steadily in place with natural arm swing, clear hip shift, and planted alternating footsteps.", True),
    ("sword_swing", "The character winds up and performs a bold two-handed overhead diagonal sword swing with torso twist and follow-through.", False),
    ("greeting_wave", "The character stands in place, raises the right arm high for a friendly greeting wave, tilts the head warmly, and returns to rest.", True),
    ("happy_jump", "The character crouches down in anticipation, springs upward into a cheerful jump with arms lifted, and lands softly with knee bend.", True),
    ("sneaky_walk", "The character creeps forward in place in a low sneaky tiptoe walk with crouched knees and cautious arm balance.", True),
    ("heroic_cheer", "The character pumps both arms high overhead in a joyful celebration cheer with bouncy weight shift.", True),
]

DUAL_VIEW_TEMPLATE = (
    "Clean studio 3D turntable character animation sheet on a flat light-grey background. "
    "The left panel shows a locked orthographic FRONT view and the right panel shows a locked orthographic SIDE view "
    "of the EXACT same 3D character performing the exact same synchronized movement at the exact same timing. "
    "Keep the character proportions, silhouette, colours, and vertical divider unchanged. "
    "No camera motion, no zoom, no cuts, no extra objects. {action}"
)


def _render_dual_start_frame(verts: Any, faces: Any, width: int = 1344, height: int = 768) -> Any:
    """Render clean 1344x768 dual-panel start frame (left 672x768 FRONT, right 672x768 SIDE) with flat bg."""
    from PIL import Image, ImageDraw
    from projects.motionrig.raster import rasterize_orthographic

    panel = 672
    bg = (236, 238, 242)
    rgb_f, _ = rasterize_orthographic(verts, faces, view="front", size=panel, shaded=True, bg_rgb=bg)
    rgb_s, _ = rasterize_orthographic(verts, faces, view="side", size=panel, shaded=True, bg_rgb=bg)
    canvas = Image.new("RGB", (width, height), bg)
    y0 = (height - panel) // 2
    canvas.paste(Image.fromarray(rgb_f), (0, y0))
    canvas.paste(Image.fromarray(rgb_s), (panel, y0))
    draw = ImageDraw.Draw(canvas)
    draw.line([(panel, 0), (panel, height - 1)], fill=(195, 200, 210), width=2)
    return canvas


def _extract_foreground_mask(panel_rgb: Any, bg_rgb: tuple[int, int, int] = (236, 238, 242), thresh: float = 22.0) -> Any:
    """Estimate binary foreground silhouette mask from a studio-background pi-H3 video panel."""
    import numpy as np
    arr = np.asarray(panel_rgb, dtype=np.float32)
    # Estimate per-panel backdrop color from border strips (handles slight AI-video brightness drift!)
    border = np.concatenate([
        arr[:10, :, :].reshape(-1, 3),
        arr[-10:, :, :].reshape(-1, 3),
        arr[:, :10, :].reshape(-1, 3),
        arr[:, -10:, :].reshape(-1, 3),
    ], axis=0)
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(arr - bg[None, None, :], axis=-1)
    return dist > thresh


@app.function(
    image=image,
    gpu="B200",
    timeout=3600,
    volumes={"/mnt/motionrig": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def generate_pih3_batch(
    split_name: str = "test",
    max_chars: int = 12,
    actions_per_char: int = 3,
    num_steps: int = 4,
    num_frames: int = 73,
) -> dict[str, Any]:
    """Generate real synchronized dual-view pi-H3 videos + extracted 6-frame filmstrips & masks."""
    import numpy as np
    import torch
    from PIL import Image
    from diffusers import ComponentsManager
    from diffusers.utils import encode_video
    from lakonlab.models.architectures import RGBColorEncoder
    from lakonlab.models.architectures.diffusers.attention import default_attention_backend, set_attention_backends
    from lakonlab.models.architectures.diffusers.minimax_h3 import MiniMaxH3SolAttnProcessor
    from lakonlab.models.diffusions.schedulers import FlowEulerODEScheduler
    from lakonlab.ops import quantize_frozen_linears
    from lakonlab.pipelines.pipeline_minimax_h3 import MiniMaxH3DWDBlocks
    from lakonlab.pipelines.utils import load_lakonlab_adapter

    t0 = time.time()
    max_raw_t = {2: 0.93, 4: 0.96}[num_steps]
    manager = ComponentsManager()
    pipe = MiniMaxH3DWDBlocks().init_pipeline("multimodalart/MiniMax-H3-Pruned", components_manager=manager)
    pipe.load_components(
        names=["text_encoder", "tokenizer", "processor", "vae", "audio_vae", "transformer"],
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    load_lakonlab_adapter(pipe, "Lakonik/pi-H3", subfolder=f"pi_h3_{num_steps}step_dwd_adapter")
    pipe.transformer.requires_grad_(False)
    quantize_frozen_linears(pipe.transformer, exclude_keys=["lora", "norm_out", "proj_out", "dwd_linear_head"])
    pipe.text_encoder.requires_grad_(False)
    quantize_frozen_linears(pipe.text_encoder, exclude_keys=["lm_head"])
    torch.cuda.empty_cache()
    set_attention_backends(
        pipe.transformer,
        backend=default_attention_backend("dense"),
        overrides={"self.dwd_pixel_refiner": default_attention_backend("varlen")},
    )
    try:
        for block in pipe.transformer.transformer_blocks[2:]:
            block.attn.set_processor(MiniMaxH3SolAttnProcessor())
            block.attn.set_attention_backend(default_attention_backend("short"))
    except Exception as e:
        print("Sol attention fallback:", repr(e)[:150])
    pipe.update_components(
        scheduler=FlowEulerODEScheduler(num_train_timesteps=1, shift=12.0, max_raw_t=max_raw_t, final_step_size_scale=0.6),
        audio_scheduler=FlowEulerODEScheduler(num_train_timesteps=1, shift=3.0, max_raw_t=max_raw_t, final_step_size_scale=0.6),
    )
    pipe.to("cuda")
    color_encoder = RGBColorEncoder(use_affine_norm=True, mean=(-0.03, -0.088, -0.188), std=(0.458, 0.448, 0.45)).cuda()
    print(f"pi-H3 loaded in {time.time() - t0:.1f}s", flush=True)

    # Load pre-pruned characters from cached shards
    shard_dir = Path("/mnt/motionrig/raw/axl2_pruned_shards")
    chars = []
    for sp in sorted(shard_dir.glob(f"{split_name}_chars_*.pkl")):
        with open(sp, "rb") as f:
            chars.extend(pickle.load(f))
        if len(chars) >= max_chars:
            break
    chars = chars[:max_chars]

    out_dir = Path(f"/mnt/motionrig/pih3_videos/{split_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []

    H, W = 768, 1344
    panel = 672
    y0 = (H - panel) // 2

    for ci, ch in enumerate(chars):
        uuid = ch["uuid"] or f"{split_name}_{ci}"
        verts = ch["vertices"].astype(np.float64)
        faces = ch["faces"]
        start_img = _render_dual_start_frame(verts, faces, width=W, height=H)
        start_path = out_dir / f"{uuid}_start.png"
        start_img.save(start_path)

        for ai in range(actions_per_char):
            act_key, act_desc, loop_flag = DUAL_PANEL_PROMPTS[(ci + ai) % len(DUAL_PANEL_PROMPTS)]
            prompt = DUAL_VIEW_TEMPLATE.format(action=act_desc)
            seed = 7000 + ci * 100 + ai
            tg = time.time()
            out = pipe(
                prompt=prompt,
                image=start_img,
                height=H,
                width=W,
                num_frames=num_frames,
                num_inference_steps=num_steps,
                generator=torch.Generator().manual_seed(seed),
                output=["dwd_pixels"],
            )
            vid = color_encoder.decode(out.pop("dwd_pixels")).add_(1).mul_(0.5).clamp_(0, 1)
            frames_np = (vid[0].permute(1, 2, 3, 0).float().cpu().numpy() * 255.0).round().astype(np.uint8)
            elapsed = round(time.time() - tg, 1)

            clip_id = f"{uuid}__{act_key}"
            mp4_path = out_dir / f"{clip_id}.mp4"
            encode_video(frames_np.astype(np.float32) / 255.0, fps=24, output_path=str(mp4_path))

            # Sample 6 evenly spaced keyframes -> build calibrated 6x2 filmstrip (144px panels) + 96px masks!
            kf_idxs = np.linspace(0, len(frames_np) - 1, 6).round().astype(int)
            film = Image.new("RGB", (144 * 6, 144 * 2), (236, 238, 242))
            f_masks = []
            s_masks = []
            for k_i, fi in enumerate(kf_idxs):
                fr = frames_np[fi]
                left_crop = Image.fromarray(fr[y0 : y0 + panel, :panel])
                right_crop = Image.fromarray(fr[y0 : y0 + panel, panel:])
                film.paste(left_crop.resize((144, 144), Image.Resampling.LANCZOS), (k_i * 144, 0))
                film.paste(right_crop.resize((144, 144), Image.Resampling.LANCZOS), (k_i * 144, 144))
                f_masks.append(_extract_foreground_mask(left_crop.resize((96, 96), Image.Resampling.BILINEAR)))
                s_masks.append(_extract_foreground_mask(right_crop.resize((96, 96), Image.Resampling.BILINEAR)))

            film_path = out_dir / f"{clip_id}_film.png"
            film.save(film_path)
            mask_path = out_dir / f"{clip_id}_masks.npz"
            np.savez_compressed(mask_path, front=np.stack(f_masks), side=np.stack(s_masks))

            manifest.append({
                "clip_id": clip_id,
                "char_uuid": uuid,
                "action_key": act_key,
                "caption": act_desc,
                "loop": loop_flag,
                "seed": seed,
                "gen_seconds": elapsed,
                "mp4": str(mp4_path),
                "start_png": str(start_path),
                "film_png": str(film_path),
                "masks_npz": str(mask_path),
            })
            print(f"[{len(manifest)}] {clip_id}: {elapsed}s", flush=True)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    vol.commit()
    return {"split": split_name, "clips_generated": len(manifest), "out_dir": str(out_dir)}


@app.local_entrypoint()
def main(split_name: str = "test", max_chars: int = 12, actions_per_char: int = 3) -> None:
    res = generate_pih3_batch.remote(split_name=split_name, max_chars=max_chars, actions_per_char=actions_per_char)
    print("PIH3_BATCH_DONE:", res)
