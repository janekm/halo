"""Probe Seed3D/Articulation-XL2.0 and codepawl mocap GLB datasets on Modal and cache on Volume."""
from __future__ import annotations

import json
from pathlib import Path
import modal

app = modal.App("motionrig-data-probe")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "huggingface_hub>=0.28",
        "datasets>=3.0",
        "numpy>=2.0",
        "pandas>=2.2",
        "pyarrow>=18.0",
        "pygltflib>=1.16",
        "scipy>=1.14",
        "pillow>=11.0",
        "trimesh>=4.5",
    )
    .env({
        "HF_HOME": "/mnt/motionrig/hf",
        "HF_HUB_ENABLE_HF_TRANSFER": "0",
    })
)

vol = modal.Volume.from_name("halo-motionrig", create_if_missing=True, version=2)


@app.function(
    image=image,
    cpu=8,
    memory=32768,
    timeout=3600,
    volumes={"/mnt/motionrig": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def probe_all() -> dict:
    import numpy as np
    import pandas as pd
    from huggingface_hub import hf_hub_download, HfApi

    raw_dir = Path("/mnt/motionrig/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {}

    # 1. Articulation-XL2.0 metadata + diverse_pose_test (smaller first!)
    api = HfApi()
    axl_files = api.list_repo_tree("Seed3D/Articulation-XL2.0", repo_type="dataset")
    report["axl_files"] = [
        {"path": f.path, "size_mb": round(getattr(f, "size", 0) / 1e6, 1)}
        for f in axl_files
        if hasattr(f, "size")
    ]
    print("AXL files:", json.dumps(report["axl_files"], indent=2))

    meta_path = hf_hub_download(
        "Seed3D/Articulation-XL2.0",
        "meta_Articulation_XL_2.0.csv",
        repo_type="dataset",
        local_dir=str(raw_dir / "axl2"),
    )
    df = pd.read_csv(meta_path)
    report["axl_meta_rows"] = len(df)
    report["axl_meta_cols"] = list(df.columns)
    if "category_label" in df.columns:
        report["axl_top_categories"] = df["category_label"].value_counts().head(25).to_dict()
    if "joint_count" in df.columns:
        report["axl_joint_count_quantiles"] = {
            str(q): float(df["joint_count"].quantile(q)) for q in [0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
        }

    test_npz_path = hf_hub_download(
        "Seed3D/Articulation-XL2.0",
        "articulation_xlv2_diverse_pose_test.npz",
        repo_type="dataset",
        local_dir=str(raw_dir / "axl2"),
    )
    # Inspect structure of NPZ
    d = np.load(test_npz_path, allow_pickle=True)
    keys = list(d.files)
    report["axl_test_npz_keys"] = keys[:20]
    report["axl_test_npz_count"] = len(keys)
    first_val = d[keys[0]]
    sample_info = {"key0": keys[0], "type": str(type(first_val)), "dtype": str(first_val.dtype), "shape": list(first_val.shape)}
    if first_val.dtype == object and first_val.ndim == 0:
        item = first_val.item()
        if isinstance(item, dict):
            sample_info["item_keys"] = {
                k: (list(v.shape) if hasattr(v, "shape") else type(v).__name__)
                for k, v in item.items()
            }
            if "joint_names" in item:
                sample_info["sample_joint_names"] = [str(x) for x in list(item["joint_names"])[:25]]
            if "joints" in item:
                j = np.asarray(item["joints"], float)
                sample_info["joints_min"] = np.round(j.min(0), 3).tolist()
                sample_info["joints_max"] = np.round(j.max(0), 3).tolist()
            if "vertices" in item:
                v = np.asarray(item["vertices"], float)
                sample_info["verts_min"] = np.round(v.min(0), 3).tolist()
                sample_info["verts_max"] = np.round(v.max(0), 3).tolist()
    elif keys and "vertices" in keys:
        sample_info["flat_shapes"] = {k: list(d[k].shape) for k in keys[:15]}
    report["axl_test_sample"] = sample_info

    # Check how many diverse_pose_test items have Mixamo/humanoid/quadruped/tail/wing/ear joint names
    if len(keys) > 10 and first_val.dtype == object:
        role_counts = {"mixamo_or_biped": 0, "has_tail": 0, "has_wing": 0, "has_ear": 0, "has_jaw": 0, "n_joints_8_40": 0}
        sample_names_pool = []
        for k in keys[:200]:
            it = d[k].item()
            if not isinstance(it, dict):
                continue
            jnames = [str(x).lower() for x in it.get("joint_names", [])]
            joined = " ".join(jnames)
            nj = len(it.get("joints", []))
            if 8 <= nj <= 40:
                role_counts["n_joints_8_40"] += 1
            if any(t in joined for t in ("hips", "pelvis", "thigh", "upleg", "spine")) and any(t in joined for t in ("arm", "shoulder", "hand")):
                role_counts["mixamo_or_biped"] += 1
            if "tail" in joined:
                role_counts["has_tail"] += 1
            if "wing" in joined:
                role_counts["has_wing"] += 1
            if "ear" in joined:
                role_counts["has_ear"] += 1
            if "jaw" in joined:
                role_counts["has_jaw"] += 1
            if len(sample_names_pool) < 5:
                sample_names_pool.append(jnames[:15])
        report["axl_200_role_counts"] = role_counts
        report["axl_sample_name_lists"] = sample_names_pool

    # 2. Probe codepawl mocap datasets (metadata / first parquet row)
    mocap_info = {}
    for repo in [
        "codepawl/100style-glb",
        "codepawl/cmu-mocap-glb",
        "codepawl/rocketbox-motions-glb",
        "codepawl/parkour-mocap-glb",
    ]:
        try:
            tree = list(api.list_repo_tree(repo, repo_type="dataset"))
            top = [f.path for f in tree]
            info = {"top_paths": top[:15]}
            # Check metadata.jsonl or data parquet
            for cand in ["metadata.jsonl", "data/train-00000-of-00001.parquet", "data/train-00000-of-00002.parquet", "data/train-00000-of-00003.parquet"]:
                try:
                    p = hf_hub_download(repo, cand, repo_type="dataset", local_dir=str(raw_dir / repo.replace("/", "__")))
                    if cand.endswith(".parquet"):
                        pdf = pd.read_parquet(p)
                        info["parquet_cols"] = list(pdf.columns)
                        info["parquet_rows_shard0"] = len(pdf)
                        # Print non-binary columns of first 3 rows
                        small_cols = [c for c in pdf.columns if not str(pdf[c].dtype).startswith("object") or (len(pdf) and not isinstance(pdf[c].iloc[0], (bytes, bytearray)))]
                        info["sample_rows"] = pdf[small_cols].head(3).astype(str).to_dict(orient="records")
                    else:
                        lines = Path(p).read_text().splitlines()[:3]
                        info["metadata_sample"] = [json.loads(l) for l in lines]
                    break
                except Exception:
                    continue
            mocap_info[repo] = info
        except Exception as e:
            mocap_info[repo] = {"error": str(e)}
    report["mocap"] = mocap_info

    (raw_dir / "probe_report.json").write_text(json.dumps(report, indent=2))
    vol.commit()
    print(json.dumps(report, indent=2))
    return report


@app.local_entrypoint()
def main() -> None:
    probe_all.remote()
