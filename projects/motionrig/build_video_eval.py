"""Build a character-balanced video split from held-out MotionRig reference motions."""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from datasets import Dataset, load_from_disk
from PIL import Image

from .eval_video_fit import _reference
from .raster import make_motion_filmstrip, rasterize_orthographic


def _mask(points, faces, view):
    _, mask = rasterize_orthographic(points, faces, view=view, size=96, shaded=False)
    buffer = io.BytesIO()
    Image.fromarray(mask.astype(np.uint8) * 255).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def video_rows(dataset, meshes):
    # Keep the original 24 videos. Use one fresh video for every remaining test character.
    originals = [row for row in dataset if row["task_type"] == "video_to_rig_anim"]
    used = {row["char_uuid"] for row in originals}
    if len(used) != len(originals):
        raise ValueError("Expected unique video character IDs")
    yield from originals
    for row in dataset:
        uid = row["char_uuid"]
        if uid in used or row["task_type"] == "static_rig":
            continue
        used.add(uid)
        with np.load(meshes / f"{uid}.npz", allow_pickle=False) as archive:
            mesh = dict(archive)
        meta = json.loads(row["eval_meta"])
        posed = _reference(mesh, meta)
        faces = mesh["faces"]
        for view in ("front", "side"):
            meta[f"gt_{view}_masks_b64"] = [_mask(frame, faces, view) for frame in posed]
        messages = json.loads(row["prompt"])
        label = json.loads(messages[-1]["content"])
        label.pop("fixes", None)
        times = [frame["t"] for frame in label["motion"]["keyframes"]]
        film = make_motion_filmstrip(posed, faces, times, panel_size=144)
        prompt = (
            "Task: video_to_rig_anim.\n"
            "Image 1 shows calibrated FRONT/SIDE/BACK rest views of an unrigged 3D character. "
            "Image 2 shows a synchronized 6-keyframe motion filmstrip (top row FRONT (X,Z), bottom row SIDE (+Y,Z), "
            f'timestamps t={times}) for action: "{row["caption"]}".\n'
            "Jointly predict (1) a motion-suited 3D skeleton (marking active chains, limits, and skinning stiffness) "
            "and (2) the 6-keyframe 3D joint positions and floor contacts matching the video without floor penetration or bone stretching."
        )
        messages[1]["content"] = [{"type": "image"}, {"type": "image"}, {"type": "text", "text": prompt}]
        messages[-1]["content"] = json.dumps(label, separators=(",", ":"))
        yield {
            **row,
            "task_type": "video_to_rig_anim",
            "id": f"additional_{uid}_video_to_rig_anim",
            "images": [row["images"][0], film],
            "prompt": json.dumps(messages),
            "eval_meta": json.dumps(meta, separators=(",", ":")),
        }
    if len(used) != len(set(dataset["char_uuid"])):
        raise ValueError("Expected a motion on every character")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--meshes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset = load_from_disk(str(args.dataset))
    videos = Dataset.from_list(list(video_rows(dataset, args.meshes)), features=dataset.features)
    videos.save_to_disk(str(args.output))


if __name__ == "__main__":
    main()
