"""Construct a reproducible deformation challenge from Quaternius CC0 clips.

The reference armature can already be posed. Use the inverse bind matrices
to recover joint positions, checking the rest coordinate frame independently
from the node that instantiates the skinned mesh.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
from pygltflib import GLTF2

from .bare_mesh import export_mesh
from .mocap_retarget import _read_accessor
from .rig_import import mesh_skin, sample_transform, world_matrices
from .schema import normalize_mesh_and_joints

REVISION = "e47a86cdc6a7c57ea8c8e515602953da2e24c50e"
ROOT = f"https://raw.githubusercontent.com/trebeljahr/quaternius-showcase/{REVISION}/public/glb"
PACKS = {
    "animals_pack": "Alpaca Bull Cow Deer Donkey Fox Horse Husky ShibaInu Stag Wolf",
    "dinosaurs_pack": "Apatosaurus Parasaurolophus Stegosaurus Trex Triceratops Velociraptor",
    "easy_enemies_pack": "Frog Rat Snake Spider",
}
# Exclude Horse_White (identical geometry), Snake_angry (expression variant)
# and Wasp (nonfinite reference weights). Take the first of each pack for development.
DEVELOPMENT = frozenset(("Alpaca", "Apatosaurus", "Frog"))


def actions(clips):
    """Two calibration and two distinct transfer actions, selected by name."""
    remaining = list(clips)

    def take(*prefixes):
        for prefix in prefixes:
            for i, clip in enumerate(remaining):
                name = clip.name.lower().split("|")[-1]
                if "animalarmature|" not in clip.name.lower():
                    name = name.split("_", 1)[-1]
                if name.startswith(prefix):
                    return remaining.pop(i)
        raise ValueError(f"No clip for {prefixes}")

    return take("idle"), take("walk", "jump"), take("gallop", "run", "attack"), take("jump", "death")


def interpolate(gltf, clip, samples):
    data = gltf.binary_blob()
    inputs = {s.input: _read_accessor(gltf, data, s.input) for s in clip.samplers}
    start = min(t[0] for t in inputs.values())
    end = max(t[-1] for t in inputs.values())
    if end <= start:
        raise ValueError("Expected a nonempty motion interval")
    times = np.linspace(float(start), float(end), samples)
    overrides = {}
    for channel in clip.channels:
        key = channel.target.path
        sampler = clip.samplers[channel.sampler]
        x = inputs[sampler.input]
        y = _read_accessor(gltf, data, sampler.output)
        overrides[channel.target.node, key] = sample_transform(key, sampler.interpolation, times, x, y)
    return times, overrides


def convert(source: Path, samples=33):
    gltf = GLTF2().load(str(source))
    clips = dict(zip(("probe0", "probe1", "transfer0", "transfer1"), actions(gltf.animations), strict=True))
    return convert_actions(gltf, clips, samples)


def _bind_frame(world, piece, node):
    """Resolve two bind conventions without applying the mesh transform to animated vertices."""
    default = world[piece.joint_nodes] @ piece.inverse
    # Some exporters leave a scale or translation on the mesh node even though
    # the default joint palette already reproduces the raw POSITION accessor.
    if np.allclose(default, np.eye(4), atol=1e-4, rtol=0):
        return np.eye(4)
    # In the posed animal pack, several unchanged joints still carry the common
    # bind-shape transform. Require independent evidence for that coordinate frame.
    bind = world[node]
    matches = np.isclose(default, bind, atol=2e-4, rtol=2e-5).all(axis=(1, 2))
    if not matches.any():
        raise ValueError("No joint supports the proposed bind frame")
    return bind


def convert_actions(gltf, clips, samples):
    """Combine skinned pieces only after checking they use the same world-space bind."""
    skin = mesh_skin(gltf, skin_index=0)
    world = world_matrices(gltf, skin.node_parents)[0]
    points, triangles, indices, weights = [], [], [], []
    for k in range(len(gltf.skins)):
        piece = skin if k == 0 else mesh_skin(gltf, skin_index=k)
        node, = (i for i, n in enumerate(gltf.nodes) if n.skin == k)
        bind = _bind_frame(world, piece, node)
        local = piece.inverse @ np.linalg.inv(bind)
        if k == 0:
            inverse = local
        elif piece.joint_nodes != skin.joint_nodes or not np.allclose(inverse, local, atol=2e-5, rtol=2e-5):
            raise ValueError("The pieces have different skeletons or bind frames")
        triangles.append(piece.faces + sum(map(len, points)))
        points.append(piece.vertices @ bind[:3, :3].T + bind[:3, 3])
        indices.append(piece.indices)
        weights.append(piece.weights)
    rest = np.concatenate(points)
    joints = np.linalg.inv(inverse)[:, :3, 3]
    vertices, pivots, norm = normalize_mesh_and_joints(rest, joints)
    geometry = {
        "vertices": vertices.astype("f"), "faces": np.concatenate(triangles).astype("i"), "pivots": pivots.astype("f"),
        "indices": np.concatenate(indices).astype("i"), "weights": np.concatenate(weights).astype("f"),
        "parents": skin.parents.astype("i"),
    }
    # Express the native transforms in the calibrated box by conjugation.
    box = np.eye(4)
    box[:3, :3] = np.eye(3)[[0, 2, 1]] * norm["scale"]
    box[:3, 3] = [500, 500, 0] - norm["scale"] * np.array([*norm["center_xy"], norm["floor_z_raw"]])
    output = {}
    for name, clip in clips.items():
        times, channels = interpolate(gltf, clip, samples)
        animated = world_matrices(gltf, skin.node_parents, samples, channels)[:, skin.joint_nodes]
        full = box @ animated @ inverse @ np.linalg.inv(box)
        if not np.isfinite(full).all():
            raise ValueError("Invalid replay")
        output[name] = (clip.name, {
            "linear": full[:, :, :3, :3].astype("f"), "translation": full[:, :, :3, 3].astype("f"), "times": times,
        })
    return geometry, output


def build(cache, output):
    records = []
    (output / "bare").mkdir(exist_ok=True, parents=True)
    for pack, names in PACKS.items():
        for name in names.split():
            relative = f"{pack}/{name}.glb"
            source = cache / relative
            if not source.exists():
                source.parent.mkdir(exist_ok=True, parents=True)
                with urllib.request.urlopen(f"{ROOT}/{relative}", timeout=60) as response:
                    source.write_bytes(response.read())
            geometry, clips = convert(source)
            group = "dev" if name in DEVELOPMENT else "holdout"
            folder = output / group / name
            folder.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(folder / "reference.npz", **geometry)
            export_mesh(geometry["vertices"], geometry["faces"], output / "bare" / f"{name}.glb")
            for key, (_, motion) in clips.items():
                np.savez_compressed(folder / f"{key}.npz", **motion)
            records.append({
                "file": relative, "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "group": group, "clips": {k: v[0] for k, v in clips.items()},
            })
    (output / "sources.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build(args.cache, args.output)
