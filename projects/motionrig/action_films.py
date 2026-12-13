"""Two unseen native actions per mesh with matched and counterfactual prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from pygltflib import GLTF2

from .animal_study import ROOT, convert_actions
from .bare_mesh import export_mesh
from .native_films import CENTER
from .raster import make_motion_filmstrip, make_rest_sheet
from .rignet_mesh import geometry_hash
from .rocketbox import load_surface

SOURCES = Path(__file__).parent / "artifacts/new_actions/sources.json"
STAMPS = [0., .2, .4, .6, .8, 1.]


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def make_actor(job):
    record, cache, output = job
    name = record["name"]
    pack, label = name.split("__")
    path = cache / (name + ".glb")
    if not path.is_file():
        with urllib.request.urlopen(f"{ROOT}/{pack}/{label}.glb", timeout=60) as response:
            path.write_bytes(response.read())
    if digest(path) != record["sha256"]:
        raise ValueError(f"Asset version mismatch for {name}")
    gltf = GLTF2().load(str(path))
    actions = {a.name.split("|")[-1]: a for a in gltf.animations}
    if len(actions) != len(gltf.animations):
        raise ValueError("Duplicate action names")
    selected = {k: actions[k] for k in record["actions"]}
    mesh, clips = convert_actions(gltf, selected, 31)
    v, f = mesh["vertices"], mesh["faces"]
    export_mesh(v, f, output / "bare" / (name + ".glb"))
    sequences = np.stack([load_surface(mesh, clip) for _, clip in clips.values()])
    targets = sequences[:, ::6]
    if targets.shape[:2] != (2, 6) or not np.isfinite(targets).all() or np.array_equal(*targets):
        raise ValueError(f"Expected two finite and distinct actions for {name}")
    # The same camera and floor cover both actions. The reference is stored
    # separately and the generation stage receives only the two PNG views.
    horizontal = max(np.max(np.abs(x[..., :2] - CENTER[:2])) for x in (v, targets))
    top = max(x[..., 2].max() for x in (v, targets))
    zoom = min(1., 475. / horizontal, 903. / top)
    ref = output / "reference" / (name + ".npz")
    np.savez_compressed(ref, **mesh, surfaces=sequences.astype("f"), zoom=zoom)
    images = {}
    for variant in ("train", "physical"):
        side = variant == "physical"
        views = [make_rest_sheet((v - CENTER) * zoom + CENTER, f, panel_size=224, side_from_negative_x=side)]
        for surface in targets:
            views.append(make_motion_filmstrip(
                (surface - CENTER) * zoom + CENTER, f, STAMPS, panel_size=144, side_from_negative_x=side,
            ))
        hashes = []
        for suffix, view in zip(("rest", "0", "1"), views, strict=True):
            file = output / "films" / f"{name}_{variant}_{suffix}.png"
            view.save(file)
            hashes.append(digest(file))
        images[variant] = hashes
    return {
        "name": name, "images": images, "geometry": geometry_hash(v), "reference": digest(ref),
        "source": record["sha256"], "vertices": len(v), "zoom": float(zoom),
        "motion": [hashlib.sha256(c["linear"].tobytes() + c["translation"].tobytes()).hexdigest()
                   for _, c in clips.values()],
    }


def prepare(cache, output, workers):
    inputs = json.loads(SOURCES.read_text())
    cache.mkdir(exist_ok=True, parents=True)
    for part in ("bare", "reference", "films"):
        (output / part).mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(workers) as pool:
        records = list(pool.map(make_actor, [(row, cache, output) for row in inputs]))
    if len(records) != 24 or len({r["name"] for r in records}) != len(records):
        raise ValueError("Incomplete action-pair cohort")
    (output / "films/index.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")


def read_variant(folder, record, variant):
    result = []
    for suffix, expected in zip(("rest", "0", "1"), record["images"][variant], strict=True):
        path = folder / (record["name"] + f"_{variant}_{suffix}.png")
        if digest(path) != expected:
            raise ValueError("Image has changed")
        with Image.open(path) as view:
            result.append(view.convert("RGB"))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    prepare(args.cache, args.output, args.workers)
