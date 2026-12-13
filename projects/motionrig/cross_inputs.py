"""Rebuild the caption-blind cross-action inputs and their repeated-rest controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .native_films import CENTER, PROMPT, STAMPS
from .raster import make_motion_filmstrip, make_rest_sheet
from .schema import SYSTEM_PROMPT

HERE = Path(__file__).resolve().parent
SOURCES = HERE / "artifacts/cross_action/sources.json"
REVISION = "9e12c244ad281d644b94e01f23c07bc0f4b46709"
URL = f"https://huggingface.co/datasets/codepawl/quaternius-glb/resolve/{REVISION}/"
MODEL = "meta-models/Muse-Glimmer-30B"
MODEL_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
TEMPLATE = HERE.parents[1] / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
STEPS = (0, 6, 12, 20, 26, 32)
TIMES = [i / 16 for i in STEPS]


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _render(job):
    # The generation worker only needs the anonymous PNGs and their checksums.
    import cv2  # noqa: PLC0415
    from pygltflib import GLTF2  # noqa: PLC0415

    from .animal_study import convert_actions  # noqa: PLC0415
    from .bare_mesh import export_mesh  # noqa: PLC0415
    from .matte_tracks import render  # noqa: PLC0415
    from .matte_transfer import ZOOM  # noqa: PLC0415
    from .rignet_mesh import geometry_hash  # noqa: PLC0415
    from .rocketbox import load_surface  # noqa: PLC0415

    cv2.setNumThreads(1)
    root, cache, key, row = job
    name = row["name"]
    src = cache / (name + ".glb")
    if not src.exists():
        with urllib.request.urlopen(URL + urllib.parse.quote(row["source"]), timeout=45) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Source checksum mismatch for {name}")
        src.write_bytes(data)
    if _sha(src) != row["sha256"]:
        raise ValueError(f"Wrong cached file for {name}")
    asset = GLTF2().load_binary(str(src))
    actions = {a.name: a for a in asset.animations}
    if len(actions) != len(asset.animations) or any(n.mesh is not None and n.skin is None for n in asset.nodes):
        raise ValueError("Expected unique action names and skinned meshes")
    mesh, motions = convert_actions(asset, {k: actions[k] for k in row["motion"]}, 33)
    x, f = mesh["vertices"].astype(float), mesh["faces"]
    surface = np.stack([load_surface(mesh, clip) for _, clip in motions.values()])
    if surface.shape != (2, 33, len(x), 3) or not np.isfinite(surface).all() or np.array_equal(*surface):
        raise ValueError("Invalid or repeated actions")
    reference = root / "reference" / (name + ".npz")
    np.savez_compressed(reference, **mesh, surfaces=surface)
    bare = root / "bare" / (key + ".glb")
    export_mesh(mesh["vertices"], f, bare)

    # The held-out action cannot set the exposure, zoom, or scale of the other clip.
    zoom = float(min(1.0, 467 / np.max(np.abs(x[:, :2] - CENTER[:2])), 838 / x[:, 2].max()))

    def project(v):
        return (v - CENTER) * zoom + CENTER

    def film(v):
        return make_motion_filmstrip(project(v), f, TIMES, panel_size=144, side_from_negative_x=True)

    images = {
        "rest": make_rest_sheet(project(x), f, panel_size=224, side_from_negative_x=True),
        "still": film(np.repeat(x[None], 6, axis=0)),
    }
    clips = []
    for i, track in enumerate(surface):
        images[str(i)] = film(track[list(STEPS)])
        path = root / "media/grey" / f"{name}-{i}.npz"
        grey = render(x, f, track[::2], size=320, zoom=ZOOM)
        if grey.shape != (2, 17, 320, 320):
            raise ValueError("Wrong calibration cameras")
        np.savez_compressed(path, x=x, f=f, images=grey)
        clips.append(_sha(path))
    hashes = {}
    for tag, image in images.items():
        path = root / "films" / f"{key}-{tag}.png"
        image.save(path)
        hashes[tag] = _sha(path)
    return {
        **row, "model": name, "reference": _sha(reference), "positions": geometry_hash(x),
        "bare": _sha(bare), "zoom": zoom, "images": hashes, "clips": clips,
    }


def prepare(root, cache, workers):
    rows = json.loads(SOURCES.read_text())
    names = {f"m{i:03d}": r["name"] for i, r in enumerate(rows)}
    if len(set(names.values())) != 29 or len(rows) != 29 or len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Missing or repeated subjects")
    root.mkdir(exist_ok=False, parents=True)
    cache.mkdir(exist_ok=True, parents=True)
    for folder in ("bare", "films", "media/grey", "reference", "study"):
        (root / folder).mkdir(parents=True)
    jobs = [(root, cache, k, row) for k, row in zip(names, rows, strict=True)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        selection = list(pool.map(_render, jobs))
    index = [{"key": k, "hashes": r["images"]} for k, r in zip(names, selection, strict=True)]
    metadata = {"study/lookup.json": names, "study/selection.json": selection, "films/index.json": index}
    for path, data in metadata.items():
        (root / path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    lock = {"source_revision": REVISION, "manifest": {p: _sha(root / p) for p in metadata}}
    (root / "study/freeze.json").write_text(json.dumps(lock, indent=2) + "\n")


def read_films(folder):
    entries = json.loads((folder / "index.json").read_text())
    groups = {}
    for i, record in enumerate(entries):
        key = f"m{i:03d}"
        if set(record) != {"key", "hashes"} or record["key"] != key:
            raise ValueError("Expected anonymous actors in order")
        if set(record["hashes"]) != {"0", "1", "rest", "still"}:
            raise ValueError("Expected two motions, rest sheet and still control")
        groups[key] = {}
        for tag, expected in record["hashes"].items():
            path = folder / f"{key}-{tag}.png"
            if _sha(path) != expected:
                raise ValueError(f"Changed image {path}")
            with Image.open(path) as im:
                groups[key][tag] = im.convert("RGB")
    return groups


def generate(root, label, adapter):
    from .eval_motionrig import _generate_batch, _load_model_and_processor  # noqa: PLC0415

    images = read_films(root / "films")
    if len(images) != 29 or not TEMPLATE.is_file():
        raise ValueError("Missing images or Glimmer chat template")
    prompt = PROMPT.replace(str(STAMPS), str(TIMES))
    if str(TIMES) not in prompt or prompt == PROMPT:
        raise ValueError("Timestamps do not match film")
    model, processor = _load_model_and_processor(MODEL, adapter if label == "sft" else None, MODEL_REVISION, str(TEMPLATE))
    with (root / (label + ".jsonl")).open("x") as out:
        for i in range(0, len(images), 15):
            keys = list(images)[i:i + 15]
            for clip in ("0", "1", "still"):
                jobs = [([images[k]["rest"], images[k][clip]], SYSTEM_PROMPT, prompt) for k in keys]
                texts = _generate_batch(model, processor, jobs, seed=42, max_new_tokens=2600, temperature=0.0)
                for key, text in zip(keys, texts, strict=True):
                    print(json.dumps({"key": key, "clip": clip, "text": text}), file=out)
                out.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "base", "sft"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--cache", type=Path, help="Source GLBs by name, defaults to ROOT/store")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--adapter", default="janekm/motionrig-glimmer-30b-sft")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.root, args.cache or args.root / "store", args.workers)
    else:
        generate(args.root, args.stage, args.adapter)


if __name__ == "__main__":
    main()
