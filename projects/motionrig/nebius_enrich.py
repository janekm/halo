"""Enrich MotionRig mocap clip descriptions into rich biomechanical prompts via Nebius Token Factory.

Reads our extracted 340 mocap clips (/mnt/motionrig/raw/mocap_kfs_v1.{json,npz}), computes exact
3D kinematic summaries (hip bounce, stride span, peak hand speed, foot lift, torso twist), and
calls Nebius Token Factory (OpenAI-compatible endpoint, e.g. Qwen/Qwen3-235B-A22B-Instruct-2507)
to produce 4 diverse natural-language animation phrasings per clip — upgrading terse mocap labels
(e.g. `100style__Sword_FW`) into natural choreographer/game-dev prompts for `text_to_rig_anim`!

Can run either locally (against a local mocap cache) or directly on Modal using `nebius-secret`.
"""
from __future__ import annotations

import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import modal

_p = Path(__file__).resolve()
REPO_ROOT = _p.parents[2] if len(_p.parents) > 2 else Path("/workspace")

app = modal.App("motionrig-nebius-enrich")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("datasets>=3.0", "numpy>=2.0", "pillow>=11.0", "huggingface_hub>=0.28")
    .env({
        "PYTHONPATH": "/workspace",
        "HF_HOME": "/mnt/motionrig/hf",
    })
)
if modal.is_local():
    image = image.add_local_dir(str(REPO_ROOT / "projects"), remote_path="/workspace/projects")

vol = modal.Volume.from_name("halo-motionrig", create_if_missing=True, version=2)

NEBIUS_BASE_URL = os.environ.get("NEBIUS_BASE_URL", "https://api.tokenfactory.nebius.com/v1")
DEFAULT_NEBIUS_MODEL = "Qwen/Qwen3-235B-A22B-Instruct-2507"


def _compute_kinematic_summary(kfs: Any, slot_to_idx: dict[str, int]) -> dict[str, float]:
    """Summarize key 3D kinematic quantities from a (K, J, 3) mocap clip in normalized ratios."""
    import numpy as np

    arr = np.asarray(kfs, dtype=np.float64)
    # Determine vertical axis (largest span at frame 0)
    span0 = arr[0].max(axis=0) - arr[0].min(axis=0)
    height = max(float(span0.max()), 1e-4)
    up_ax = int(np.argmax(span0))

    hips_i = slot_to_idx.get("hips", 0)
    hip_z = arr[:, hips_i, up_ax]
    hip_bounce = float((hip_z.max() - hip_z.min()) / height)

    # Peak foot lift & hand travel
    foot_idxs = [slot_to_idx[k] for k in ("left_foot", "right_foot", "left_ankle", "right_ankle") if k in slot_to_idx]
    hand_idxs = [slot_to_idx[k] for k in ("left_hand", "right_hand", "left_wrist", "right_wrist") if k in slot_to_idx]

    foot_lift = 0.0
    if foot_idxs:
        fz = arr[:, foot_idxs, up_ax]
        foot_lift = float((fz.max() - fz.min()) / height)

    hand_travel = 0.0
    if hand_idxs:
        hp = arr[:, hand_idxs, :]
        step_d = np.linalg.norm(hp[1:] - hp[:-1], axis=-1).sum(axis=0).max()
        hand_travel = float(step_d / height)

    root_disp = float(np.linalg.norm(arr[-1, hips_i] - arr[0, hips_i]) / height)
    return {
        "hip_bounce_ratio": round(hip_bounce, 3),
        "foot_lift_ratio": round(foot_lift, 3),
        "hand_travel_ratio": round(hand_travel, 3),
        "root_displacement_ratio": round(root_disp, 3),
    }


def _call_nebius_chat(
    api_key: str,
    model: str,
    system_msg: str,
    user_msg: str,
    base_url: str = NEBIUS_BASE_URL,
    timeout_s: int = 60,
) -> str:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.4,
        "max_tokens": 350,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["choices"][0]["message"]["content"])


def _enrich_one_clip(clip: dict[str, Any], kin: dict[str, float], api_key: str, model: str, base_url: str) -> tuple[str, list[str]]:
    sys_msg = (
        "You are a 3D character animation director. Given a raw motion-capture clip title/metadata "
        "and measured 3D kinematic ratios, write 4 diverse, vivid, physically accurate animation prompts "
        "describing the movement for a 3D rigging & animation model. "
        "Return strict JSON: {\"prompts\": [p1, p2, p3, p4]} where:\n"
        "- p1: concise user command (6-14 words, e.g. 'Walk forward steadily with natural arm swing')\n"
        "- p2: biomechanical phase description (weight shift, limbs, ground contact, 15-28 words)\n"
        "- p3: stylized game-character action phrasing (10-20 words)\n"
        "- p4: animator timing & pose note (anticipation, main arc, follow-through, 14-26 words)."
    )
    user_msg = json.dumps({
        "clip_id": clip["clip_id"],
        "repo": clip["repo"],
        "raw_caption": clip["caption"],
        "loop": clip["loop"],
        "kinematics": kin,
    })
    raw = _call_nebius_chat(api_key, model, sys_msg, user_msg, base_url=base_url)
    obj = json.loads(raw)
    prompts = [str(x).strip() for x in obj.get("prompts", []) if str(x).strip()]
    if len(prompts) < 2:
        raise ValueError(f"Too few prompts returned: {raw[:200]}")
    return clip["clip_id"], prompts


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    timeout=1800,
    volumes={"/mnt/motionrig": vol},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("nebius-secret"),
    ],
)
def enrich_and_apply_to_dataset(
    model: str = DEFAULT_NEBIUS_MODEL,
    dataset_dir: str = "/mnt/motionrig/datasets/motionrig_v1/hf_arrow",
    hf_repo_id: str = "janekm/motionrig-v1",
    max_workers: int = 12,
) -> dict[str, Any]:
    """Call Nebius Token Factory on all 340 mocap clips and upgrade `text_to_rig_anim` prompts in motionrig_v1."""
    import shutil
    import numpy as np
    from datasets import DatasetDict, load_from_disk
    from projects.motionrig.schema import SYSTEM_PROMPT

    api_key = os.environ.get("NEBIUS_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("NEBIUS_API_KEY missing from nebius-secret!")
    base_url = os.environ.get("NEBIUS_BASE_URL", NEBIUS_BASE_URL)

    raw = Path("/mnt/motionrig/raw")
    clips_meta = json.loads((raw / "mocap_kfs_v1.json").read_text())
    npz = np.load(raw / "mocap_kfs_v1.npz")
    cache_path = raw / "nebius_enriched_captions.json"
    enriched: dict[str, list[str]] = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    todo = [c for c in clips_meta if c["clip_id"] not in enriched]
    print(f"Nebius Token Factory ({model}): enriching {len(todo)}/{len(clips_meta)} mocap clips...", flush=True)

    failed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {}
        for c in todo:
            kin = _compute_kinematic_summary(npz[f"kfs_{c['idx']}"], c["slot_to_idx"])
            futs[pool.submit(_enrich_one_clip, c, kin, api_key, model, base_url)] = c["clip_id"]
        done = 0
        for fut in as_completed(futs):
            cid = futs[fut]
            try:
                _, prompts = fut.result()
                enriched[cid] = prompts
            except Exception as e:
                failed += 1
                print(f"  nebius warn {cid}: {type(e).__name__}: {str(e)[:120]}", flush=True)
            done += 1
            if done % 50 == 0 or done == len(todo):
                print(f"  progress {done}/{len(todo)} (enriched={len(enriched)}, failed={failed})", flush=True)

    cache_path.write_text(json.dumps(enriched, indent=2))

    # Apply enriched natural-language prompts to motionrig_v1 train/test text_to_rig_anim (and align SYSTEM_PROMPT!)
    ds = load_from_disk(dataset_dir)
    upgraded_counts = {"train": 0, "test": 0}

    def _upgrade_split(split_name: str, split_ds: Any) -> Any:
        def _map_row(row: dict[str, Any], idx: int) -> dict[str, Any]:
            msgs = json.loads(row["prompt"])
            for m in msgs:
                if m.get("role") == "system":
                    m["content"] = SYSTEM_PROMPT
            src = str(row.get("source_motion", ""))
            new_cap = str(row.get("caption", ""))
            if src in enriched and enriched[src]:
                variants = enriched[src]
                # Use varied phrasing on train; deterministic p1/p2 on test
                chosen_cap = variants[idx % len(variants)] if split_name == "train" else variants[idx % 2]
                if row.get("task_type") == "text_to_rig_anim":
                    old_cap = new_cap
                    new_cap = chosen_cap
                    for m in msgs:
                        if m.get("role") == "user" and isinstance(m.get("content"), list):
                            for part in m["content"]:
                                if isinstance(part, dict) and part.get("type") == "text":
                                    part["text"] = part["text"].replace(f'"{old_cap}"', f'"{chosen_cap}"')
                    upgraded_counts[split_name] += 1
            return {"prompt": json.dumps(msgs), "caption": new_cap}

        return split_ds.map(_map_row, with_indices=True, desc=f"Applying Nebius captions to {split_name}")

    patched = DatasetDict({s: _upgrade_split(s, ds[s]) for s in ds.keys()})
    tmp_dir = Path(dataset_dir + "_nebius_tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    patched.save_to_disk(str(tmp_dir))
    shutil.rmtree(dataset_dir)
    tmp_dir.rename(dataset_dir)

    if hf_repo_id:
        patched.push_to_hub(hf_repo_id, private=True)
    vol.commit()

    sample_pairs = [
        {"clip_id": c["clip_id"], "raw": c["caption"], "enriched": enriched.get(c["clip_id"], [])[:2]}
        for c in clips_meta[:5]
    ]
    res = {
        "nebius_model": model,
        "clips_enriched": len(enriched),
        "clips_failed": failed,
        "upgraded_text_rows": upgraded_counts,
        "samples": sample_pairs,
    }
    print("NEBIUS_ENRICH_RESULT:", json.dumps(res, indent=2), flush=True)
    return res


@app.local_entrypoint()
def main(
    model: str = DEFAULT_NEBIUS_MODEL,
    dataset_dir: str = "/mnt/motionrig/datasets/motionrig_v1/hf_arrow",
    hf_repo_id: str = "janekm/motionrig-v1",
) -> None:
    res = enrich_and_apply_to_dataset.remote(model=model, dataset_dir=dataset_dir, hf_repo_id=hf_repo_id)
    print("NEBIUS_ENRICH_DONE:", json.dumps(res, indent=2))
