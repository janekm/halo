"""Audit the trusted source shards and selected Arrow rows on the build volume."""

import json
import pickle
from pathlib import Path

import modal

app = modal.App("motionrig-mesh-audit")
image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy", "pyarrow")
with image.imports():
    import numpy as np
    import pyarrow as pa

volume = modal.Volume.from_name("halo-motionrig")


@app.function(image=image, volumes={"/motionrig": volume.read_only()}, timeout=600, memory=4096, cpu=2)
def audit():

    root = Path("/motionrig")
    report = {}
    for split in ("train", "test"):
        rows = []
        for file in sorted((root / "datasets/motionrig_v1/hf_arrow" / split).glob("*.arrow")):
            with pa.memory_map(str(file)) as source:
                rows.extend(
                    pa.ipc.open_stream(source)
                    .read_all()
                    .select(["char_uuid", "source_motion", "id", "task_type", "prompt"])
                    .to_pylist()
                )
        selected = {r["char_uuid"] for r in rows}
        assets = []
        for shard in sorted((root / "raw/axl2_pruned_shards").glob(split + "_chars_*.pkl")):
            with shard.open("rb") as f:
                for m in pickle.load(f):
                    if m["uuid"] not in selected:
                        continue
                    vertices, faces, parents = m["vertices"], m["faces"], m["parents"]
                    tri = vertices[faces]
                    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
                    counts = np.bincount(m["sw_row"], minlength=len(vertices))
                    sums = np.bincount(m["sw_row"], weights=m["sw_val"], minlength=len(vertices))
                    assets.append(
                        {
                            "faces": len(faces),
                            "joints": len(parents),
                            "degenerate": bool(np.any(area < 1e-5)),
                            "nonfinite": not bool(np.isfinite(vertices).all() and np.isfinite(m["joints"]).all()),
                            "bad_tree": not bool(
                                (parents < 0).sum() == 1 and (parents < np.arange(len(parents))).all()
                            ),
                            "unweighted": bool((counts == 0).any()),
                            "over_four": bool((counts > 4).any()),
                            "out_of_schema": not 10 <= len(parents) <= 26,
                            "max_weight_error": float(np.abs(sums - 1).max()),
                            "biped": all(
                                k in m["slot_to_idx"]
                                for k in (
                                    "hips",
                                    "head",
                                    "left_upper_arm",
                                    "right_upper_arm",
                                    "left_thigh",
                                    "right_thigh",
                                )
                            ),
                        }
                    )
        assert len(assets) == len(selected)
        report[split] = {
            "rows": len(rows),
            "assets": len(assets),
            "percentiles": {
                k: np.quantile([m[k] for m in assets], [0.1, 0.5, 0.9]).tolist() for k in ["faces", "joints"]
            },
            "counts": {
                k: sum(m[k] for m in assets)
                for k in ("degenerate", "nonfinite", "bad_tree", "unweighted", "over_four", "out_of_schema", "biped")
            },
            "max_weight_error": max(m["max_weight_error"] for m in assets),
        }
    return report


@app.local_entrypoint()
def main(output: str = "/tmp/mesh-audit.json"):

    Path(output).write_text(json.dumps(audit.remote(), indent=2) + "\n")
