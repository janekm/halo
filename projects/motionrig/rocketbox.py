"""Build a fixed cross-action study from Microsoft Rocketbox's native animated GLBs.

Source: codepawl/rocketbox-motions-glb, Microsoft Rocketbox Avatar Library,
Copyright (c) 2020 Microsoft. See LICENSES.md at the pinned revision and
Gonzalez-Franco et al. (2020), doi:10.3389/frvir.2020.561558.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from pygltflib import GLTF2
from scipy.spatial.transform import Rotation, Slerp

from .bare_mesh import export_mesh
from .mocap_retarget import _read_accessor
from .rig_import import mesh_skin, world_matrices
from .schema import normalize_mesh_and_joints

REPO = "codepawl/rocketbox-motions-glb"
REVISION = "68ac3d12356eb5708b5ba0025d70bf364bcc060c"
DEVELOPMENT = frozenset(("Female_Adult_03", "Female_Adult_08", "Male_Adult_14", "Male_Adult_17"))
logger = logging.getLogger(__name__)


def split(rows):
    """Choose clips by metadata alone. Never choose a take by its measured fit."""
    for name in sorted({r["avatar"] for r in rows}):
        items = sorted((r for r in rows if r["avatar"] == name), key=lambda r: r["id"])

        def first(*styles, items=items):
            return next(item for style in styles for item in items if item["style"] == style)

        clips = (
            first("gestic_talk"), first("sit_chair"), first("documents"),
            first("dancing", "crouch"), first("other"), first("sit_table"),
        )
        if len({r["id"] for r in clips}) != len(clips):
            raise ValueError("Clips must be distinct")
        yield name, "dev" if name in DEVELOPMENT else "holdout", clips


def replay_clip(path: Path, samples: int = 33):
    """Evaluate native TRS in the glTF scene, retaining animated joint translations."""
    gltf = GLTF2().load(str(path))
    skin = mesh_skin(gltf)
    rest = world_matrices(gltf, skin.node_parents)[0, skin.joint_nodes]
    if not np.allclose(rest @ skin.inverse, np.eye(4), atol=2e-5):
        raise ValueError("Unexpected Rocketbox bind transform")
    blob = gltf.binary_blob()
    clip, = gltf.animations
    inputs = {s.input: _read_accessor(gltf, blob, s.input) for s in clip.samplers}
    longest = max(inputs.values(), key=len)
    indices = np.linspace(0, len(longest) - 1, samples).round().astype(int)
    times = longest[indices]
    if np.any(np.diff(times) <= 0):
        raise ValueError("Not enough distinct source frames")
    overrides = {}
    for channel in clip.channels:
        sampler = clip.samplers[channel.sampler]
        key = channel.target.path
        if sampler.interpolation not in {"LINEAR", "STEP"} or key not in {"translation", "rotation", "scale"}:
            raise ValueError("Unsupported animation channel")
        x = inputs[sampler.input]
        y = _read_accessor(gltf, blob, sampler.output)
        if np.array_equal(x, longest):
            values = y[indices]
        elif sampler.interpolation == "STEP":
            values = y[np.searchsorted(x, times, side="right").clip(1, len(x)) - 1]
        elif len(x) == 1:
            values = np.broadcast_to(y, (samples, y.shape[1]))
        elif key == "rotation":
            values = Slerp(x, Rotation.from_quat(y))(times.clip(x[0], x[-1])).as_quat()
        else:
            values = np.stack([np.interp(times, x, c) for c in y.T], axis=1)
        overrides[channel.target.node, key] = values
    world = world_matrices(gltf, skin.node_parents, samples, overrides)[:, skin.joint_nodes]
    vertices, pivots, norm = normalize_mesh_and_joints(skin.vertices, rest[:, :3, 3])
    posed = world @ skin.inverse
    axes = [0, 2, 1]
    rotation = posed[:, :, axes, :3][:, :, :, axes]
    shift = np.array([500, 500, 0]) - norm["scale"] * np.array([*norm["center_xy"], norm["floor_z_raw"]])
    translation = norm["scale"] * posed[:, :, axes, 3] + shift - rotation @ shift
    geometry = {
        "vertices": vertices.astype("f"),
        "faces": skin.faces.astype("i"),
        "indices": skin.indices.astype("i"),
        "weights": skin.weights.astype("f"),
        "pivots": pivots.astype("f"),
        "parents": skin.parents.astype("i"),
        "names": np.array([gltf.nodes[i].name for i in skin.joint_nodes]),
    }
    return geometry, {"linear": rotation.astype("f"), "translation": translation.astype("f"), "times": times}


def load_surface(geometry, clip):
    vertices = geometry["vertices"]
    points = np.zeros((len(clip["times"]), *vertices.shape))
    for index, weight in zip(geometry["indices"].T, geometry["weights"].T, strict=True):
        positions = np.einsum("tvij,vj->tvi", clip["linear"][:, index], vertices) + clip["translation"][:, index]
        points += positions * weight[:, None]
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite reference movement")
    return points


def download(filename):
    return Path(hf_hub_download(REPO, filename, repo_type="dataset", revision=REVISION))


def build(output: Path):
    rows = [json.loads(line) for line in download("metadata.jsonl").read_text().splitlines()]
    output.mkdir(parents=True, exist_ok=True)
    (output / "LICENSES.md").write_bytes(download("LICENSES.md").read_bytes())
    (output / "bare").mkdir(exist_ok=True)
    records = []
    for name, group, clips in split(rows):
        logger.info("Processing %s", name)
        folder = output / group / name
        folder.mkdir(parents=True, exist_ok=True)
        reference = None
        for i, row in enumerate(clips):
            source = download(row["files"]["engine"])
            if source.stat().st_size != row["engine_bytes"]:
                raise ValueError("Incomplete engine GLB")
            geometry, motion = replay_clip(source)
            if reference is None:
                reference = geometry
                export_mesh(geometry["vertices"], geometry["faces"], output / "bare" / f"{name}.glb")
                np.savez_compressed(folder / "reference.npz", **geometry)
            else:
                for key, arr in reference.items():
                    if arr.dtype.kind == "f":
                        np.testing.assert_allclose(geometry[key], arr, atol=0.002, rtol=0)
                    else:
                        np.testing.assert_array_equal(geometry[key], arr)
            filename = f"probe{i}" if i < 3 else f"transfer{i - 3}"
            np.savez_compressed(folder / f"{filename}.npz", **motion)
            records.append({
                "group": group, "actor": name, "name": filename, "id": row["id"],
                "source": row["files"]["engine"], "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            })
    if len(records) != 72:
        raise ValueError("Expected twelve actors and six clips each")
    (output / "clips.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    logging.basicConfig(level=logging.INFO)
    build(parser.parse_args().output)
