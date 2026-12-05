"""Inspect exact internal structure of cached Articulation-XL2.0 arr_0 and 1 sample codepawl skeleton GLB."""
from __future__ import annotations

import json
from pathlib import Path
import modal

app = modal.App("motionrig-inspect-schema")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub>=0.28", "numpy>=2.0", "pygltflib>=1.16", "trimesh>=4.5")
    .env({"HF_HOME": "/mnt/motionrig/hf"})
)
vol = modal.Volume.from_name("halo-motionrig", create_if_missing=True, version=2)


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    timeout=600,
    volumes={"/mnt/motionrig": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def inspect_details() -> dict:
    import numpy as np
    from huggingface_hub import hf_hub_download
    from pygltflib import GLTF2

    raw = Path("/mnt/motionrig/raw")
    d = np.load(raw / "axl2" / "articulation_xlv2_diverse_pose_test.npz", allow_pickle=True)
    arr0 = d["arr_0"]
    out: dict = {"arr0_type": str(type(arr0)), "arr0_dtype": str(arr0.dtype), "arr0_shape": list(arr0.shape)}
    if arr0.ndim == 1 and len(arr0) > 0:
        out["num_models"] = len(arr0)
        first = arr0[0]
        if isinstance(first, dict):
            out["first_item_keys"] = {
                k: ({"shape": list(v.shape), "dtype": str(v.dtype)} if hasattr(v, "shape") else str(type(v).__name__))
                for k, v in first.items()
            }
            out["first_joint_names"] = [str(x) for x in list(first.get("joint_names", []))[:30]]
            out["first_root_index"] = int(first["root_index"]) if "root_index" in first else None
            out["first_bones_head"] = np.asarray(first.get("bones", []))[:10].tolist()
            v = np.asarray(first["vertices"], float)
            j = np.asarray(first["joints"], float)
            out["first_v_minmax"] = [np.round(v.min(0), 3).tolist(), np.round(v.max(0), 3).tolist()]
            out["first_j_minmax"] = [np.round(j.min(0), 3).tolist(), np.round(j.max(0), 3).tolist()]

            z_tall = y_tall = n_biped = n_tail = n_wing = n_good_count = 0
            sample_names = []
            for it in arr0[:200]:
                vv = np.asarray(it["vertices"], float)
                sp = vv.max(0) - vv.min(0)
                if sp[2] >= sp[1]:
                    z_tall += 1
                else:
                    y_tall += 1
                jn = [str(x).lower() for x in it.get("joint_names", [])]
                joined = " ".join(jn)
                nj = len(it.get("joints", []))
                if 10 <= nj <= 45:
                    n_good_count += 1
                if any(t in joined for t in ("hips", "pelvis", "thigh", "upleg")) and any(t in joined for t in ("arm", "shoulder", "hand")):
                    n_biped += 1
                if "tail" in joined:
                    n_tail += 1
                if "wing" in joined:
                    n_wing += 1
                if len(sample_names) < 5:
                    sample_names.append(jn[:15])
            out["stats_200"] = {
                "z_tall": z_tall, "y_tall": y_tall, "joints_10_45": n_good_count,
                "biped_named": n_biped, "has_tail": n_tail, "has_wing": n_wing,
            }
            out["sample_joint_name_lists"] = sample_names
    elif arr0.ndim == 0:
        obj = arr0.item()
        out["obj_type"] = str(type(obj))
        if isinstance(obj, dict):
            ks = list(obj.keys())
            out["num_models"] = len(ks)
            out["sample_keys"] = ks[:5]
            first = obj[ks[0]]
            out["first_item_keys"] = {
                k: ({"shape": list(v.shape), "dtype": str(v.dtype)} if hasattr(v, "shape") else str(type(v).__name__))
                for k, v in first.items()
            }
            out["first_joint_names"] = [str(x) for x in list(first.get("joint_names", []))[:30]]
            out["first_root_index"] = int(first["root_index"]) if "root_index" in first else None
            out["first_bones_head"] = np.asarray(first.get("bones", []))[:10].tolist()
            v = np.asarray(first["vertices"], float)
            j = np.asarray(first["joints"], float)
            out["first_v_minmax"] = [np.round(v.min(0), 3).tolist(), np.round(v.max(0), 3).tolist()]
            out["first_j_minmax"] = [np.round(j.min(0), 3).tolist(), np.round(j.max(0), 3).tolist()]

            # Aggregate axis orientation & role stats across first 200 models
            z_tall = 0
            y_tall = 0
            n_biped = 0
            n_tail = 0
            n_wing = 0
            n_good_count = 0
            for mk in ks[:200]:
                it = obj[mk]
                vv = np.asarray(it["vertices"], float)
                sp = vv.max(0) - vv.min(0)
                if sp[2] >= sp[1]:
                    z_tall += 1
                else:
                    y_tall += 1
                jn = [str(x).lower() for x in it.get("joint_names", [])]
                joined = " ".join(jn)
                nj = len(it.get("joints", []))
                if 10 <= nj <= 45:
                    n_good_count += 1
                if any(t in joined for t in ("hips", "pelvis", "thigh", "upleg")) and any(t in joined for t in ("arm", "shoulder", "hand")):
                    n_biped += 1
                if "tail" in joined:
                    n_tail += 1
                if "wing" in joined:
                    n_wing += 1
            out["stats_200"] = {
                "z_tall": z_tall,
                "y_tall": y_tall,
                "joints_10_45": n_good_count,
                "biped_named": n_biped,
                "has_tail": n_tail,
                "has_wing": n_wing,
            }

    # Inspect 1 sample skeleton GLB from 100style, CMU, and Rocketbox (engine)
    glb_samples = {}
    for repo, rel in [
        ("codepawl/100style-glb", "skeleton/Aeroplane_FR/Aeroplane_FR_skeleton.glb"),
        ("codepawl/cmu-mocap-glb", "skeleton/01_01-playground-forward-jumps-turn-around/01_01-playground-forward-jumps-turn-around_skeleton.glb"),
        ("codepawl/parkour-mocap-glb", "skeleton/box-vault-low-001/box-vault-low-001_skeleton.glb"),
    ]:
        p = hf_hub_download(repo, rel, repo_type="dataset", local_dir=str(raw / "glb_samples"))
        gltf = GLTF2().load(p)
        node_names = [n.name for n in (gltf.nodes or [])]
        anim_info = []
        for a in gltf.animations or []:
            anim_info.append({
                "name": a.name,
                "channels": len(a.channels),
                "samplers": len(a.samplers),
                "paths": sorted(list({c.target.path for c in a.channels})),
            })
        glb_samples[repo] = {
            "num_nodes": len(node_names),
            "node_names": node_names[:40],
            "animations": anim_info,
            "extensions_used": gltf.extensionsUsed,
        }
    out["glb_samples"] = glb_samples

    # Also search CMU & Rocketbox metadata.jsonl for sword / walk / wave / jump / dance counts
    action_counts = {}
    for repo in ("codepawl/cmu-mocap-glb", "codepawl/100style-glb", "codepawl/rocketbox-motions-glb", "codepawl/parkour-mocap-glb"):
        mp = raw / repo.replace("/", "__") / "metadata.jsonl"
        if mp.exists():
            lines = [json.loads(l) for l in mp.read_text().splitlines() if l.strip()]
            kws = ["walk", "run", "jump", "sword", "fight", "punch", "kick", "wave", "cheer", "dance", "sit", "climb", "vault", "swing", "idle"]
            cnt = {kw: 0 for kw in kws}
            ok_cnt = 0
            for row in lines:
                if row.get("retarget_ok", True) is False or row.get("contact_ok", True) is False:
                    continue
                ok_cnt += 1
                blob = " ".join(str(row.get(k, "")) for k in ("title", "description", "style", "movement", "movement_name", "category", "subcategory", "move_name")).lower()
                for kw in kws:
                    if kw in blob:
                        cnt[kw] += 1
            action_counts[repo] = {"total_rows": len(lines), "ok_rows": ok_cnt, "keyword_hits": cnt}
    out["action_counts"] = action_counts

    vol.commit()
    print(json.dumps(out, indent=2))
    return out


@app.local_entrypoint()
def main() -> None:
    inspect_details.remote()
