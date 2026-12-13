"""A caption-blind action-pair control on native rigged assets.

Render in the same box and with the same prompt for both motions. Only the
films and rest sheets enter generation. Surface tracks stay with the scorer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .raster import make_motion_filmstrip, make_rest_sheet
from .schema import SYSTEM_PROMPT

logger = logging.getLogger(__name__)
STAMPS = [0., .4, .8, 1.2, 1.6, 2.]
PROMPT = (
    "Task: video_to_rig_anim.\n"
    "Image 1 shows calibrated FRONT/SIDE/BACK rest views of an unrigged 3D character. "
    "Image 2 shows a synchronized 6-keyframe motion filmstrip (top row FRONT (X,Z), bottom row SIDE (+Y,Z), "
    f"timestamps t={STAMPS}).\n"
    "Jointly predict (1) a motion-suited 3D skeleton (marking active chains, limits, and skinning stiffness) "
    "and (2) the 6-keyframe 3D joint positions and floor contacts matching the video without floor penetration "
    "or bone stretching."
)
CENTER = np.array([500., 500., 0.])


def pair(source, pack):
    """Select clips 0 and 2 on people, and both transfer clips on animals."""
    # The generation environment has no glTF dependency.
    from .rocketbox import load_surface  # noqa: PLC0415

    with np.load(source / "reference.npz") as data:
        mesh = dict(data)
    v = mesh["vertices"]
    surfaces = []
    for i in (0, 2 if pack == "rocket" else 1):
        with np.load(source / f"transfer{i}.npz") as motion:
            points = load_surface(mesh, dict(motion))
        if len(points) != 33:
            raise ValueError("Expected 33 samples per animation")
        surfaces.append(points[[0, 6, 13, 19, 26, 32]])
    surface = np.stack(surfaces)
    # One zoom per actor keeps both actions entirely in the horizontal field.
    # The floor stays fixed and can occlude samples below z = -50.
    xy = max(np.max(np.abs(x[..., :2] - CENTER[:2])) for x in (v, surface))
    z = max(x[..., 2].max() for x in (v, surface))
    zoom = min(1., 475. / xy, 903. / z)
    return mesh, surface, float(zoom)


def sheet_images(mesh, surface, zoom):
    v, f = mesh["vertices"], mesh["faces"]
    rest = make_rest_sheet((v - CENTER) * zoom + CENTER, f, panel_size=256, side_from_negative_x=True)
    films = [
        make_motion_filmstrip((s - CENTER) * zoom + CENTER, f, STAMPS, panel_size=144, side_from_negative_x=True)
        for s in surface
    ]
    return [rest, *films]


def _render(args):
    pack, path, output = args
    name = path.parent.name
    images = sheet_images(*pair(path.parent, pack))
    hashes = []
    for label, image in zip(("rest", "0", "1"), images, strict=True):
        dest = output / f"{name}-{label}.png"
        image.save(dest)
        hashes.append(hashlib.sha256(dest.read_bytes()).hexdigest())
    return {"name": name, "pack": pack, "hashes": hashes}


def prepare(data, output, group, workers=1):
    output.mkdir(parents=True, exist_ok=True)
    jobs = [
        (pack, path, output)
        for pack in ("animals", "rocket")
        for path in sorted((data / pack / group).glob("*/reference.npz"))
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_render, jobs))
    check(rows, group)
    (output / "index.json").write_text(json.dumps(rows, indent=2) + "\n")


def check(rows, group):
    expected = {"dev": (3, 4), "holdout": (18, 8)}[group]
    actual = tuple(sum(r["pack"] == p for r in rows) for p in ("animals", "rocket"))
    if expected != actual or len({r["name"] for r in rows}) != len(rows) or len(rows) != sum(expected):
        raise ValueError("Missing or duplicate actors")


def read_images(data, row):
    images = []
    for label, digest in zip(("rest", "0", "1"), row["hashes"], strict=True):
        path = data / f"{row['name']}-{label}.png"
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed pixels on {path.name}")
        with Image.open(path) as im:
            images.append(im.convert("RGB"))
    return images


def generate(data, output, model, adapter, template, group, batch_size):
    # The rendering environment needs neither PyTorch nor PEFT.
    import torch  # noqa: PLC0415

    from .eval_motionrig import _generate_batch, _load_model_and_processor  # noqa: PLC0415

    rows = json.loads((data / "index.json").read_text())
    check(rows, group)
    images = [read_images(data, r) for r in rows]
    output.parent.mkdir(parents=True, exist_ok=True)
    net, processor = _load_model_and_processor(
        model, adapter, "1297fd7dfeac4598948a5d15886968435c81c2b7", str(template),
    )
    with output.open("x") as stream:
        for i in range(0, len(rows), batch_size):
            for action in (0, 1):
                start = time.monotonic()
                batch = [([x[0], x[1 + action]], SYSTEM_PROMPT, PROMPT) for x in images[i:i + batch_size]]
                predictions = _generate_batch(net, processor, batch, seed=42, max_new_tokens=2600, temperature=0.)
                for row, text in zip(rows[i:i + batch_size], predictions, strict=True):
                    stream.write(json.dumps({"name": row["name"], "action": action, "text": text}) + "\n")
                stream.flush()
                logger.info(
                    "Batch %s view pair %s, %d predictions in %.1f s, peak %.1f GB",
                    i, action, len(predictions), time.monotonic() - start, torch.cuda.max_memory_allocated() / 1e9,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "generate"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--group", choices=("dev", "holdout"), default="holdout")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=13)
    parser.add_argument("--model", default="meta-models/Muse-Glimmer-30B")
    parser.add_argument("--adapter")
    parser.add_argument(
        "--template", type=Path, default=Path("jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"),
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.stage == "prepare":
        prepare(args.data, args.output, args.group, args.workers)
    else:
        if not args.template.is_file():
            raise FileNotFoundError(args.template)
        generate(args.data, args.output, args.model, args.adapter, args.template, args.group, args.batch_size)


if __name__ == "__main__":
    main()
