"""Export only triangle geometry for independent mesh-to-rig baselines."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from pygltflib import GLTF2, Accessor, Asset, Attributes, Buffer, BufferView, Mesh, Node, Primitive, Scene

from .export_glb import _box_zup_to_gltf_yup


def export_mesh(vertices: np.ndarray, faces: np.ndarray, path: Path) -> None:
    """Write the same rest positions and triangle indices as the MotionRig player."""
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError("Expected finite 3D coordinates")
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or not len(faces)
        or not np.issubdtype(faces.dtype, np.integer)
        or faces.min() < 0
        or faces.max() >= len(vertices)
    ):
        raise ValueError("Expected in-range triangle indices")
    xyz = _box_zup_to_gltf_yup(vertices).astype("<f4")
    indices = faces.astype("<u4")
    blob = xyz.tobytes() + indices.tobytes()
    gltf = GLTF2(
        asset=Asset(version="2.0", generator="MotionRig"),
        scene=0,
        scenes=[Scene(nodes=[0])],
        nodes=[Node(mesh=0)],
        meshes=[Mesh(primitives=[Primitive(attributes=Attributes(POSITION=0), indices=1)])],
        buffers=[Buffer(byteLength=len(blob))],
        bufferViews=[
            BufferView(buffer=0, byteLength=xyz.nbytes, target=34962),
            BufferView(buffer=0, byteOffset=xyz.nbytes, byteLength=indices.nbytes, target=34963),
        ],
        accessors=[
            Accessor(
                bufferView=0, componentType=5126, count=len(xyz), type="VEC3",
                min=xyz.min(0).tolist(), max=xyz.max(0).tolist(),
            ),
            Accessor(bufferView=1, componentType=5125, count=indices.size, type="SCALAR"),
        ],
    )
    gltf.set_binary_blob(blob)
    gltf.save_binary(str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meshes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.meshes.glob("*.npz"))
    if not paths:
        raise ValueError("Missing mesh inputs")
    args.output.mkdir(parents=True, exist_ok=False)
    for path in paths:
        with np.load(path, allow_pickle=False) as mesh:
            export_mesh(mesh["vertices"], mesh["faces"], args.output / path.with_suffix(".glb").name)


if __name__ == "__main__":
    main()
