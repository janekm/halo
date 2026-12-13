"""Geometry-only RigNet export and a nearest-shape audit across the official split."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .bare_mesh import export_mesh
from .rignet_data import examples
from .schema import REST_HEIGHT


def canonical(vertices):
    """Uniform scale by longest side. Map Blender (x,y,z) to glTF (x,z,-y) on export."""
    low, high = vertices.min(0), vertices.max(0)
    size = (high - low).max()
    if not size > 0 or not np.isfinite(vertices).all():
        raise ValueError("Invalid source geometry")
    middle = (low + high) * .5
    middle[2] = low[2]
    linear = REST_HEIGHT / float(size) * np.array([1., -1., 1.])
    offset = np.array([500., 500., 0.]) - middle * linear
    return vertices * linear + offset, linear, offset


def geometry_hash(points):
    """Ignore permutations and duplicated seams. Quantization is 1e-5 of size."""
    xyz = np.unique(np.round(points / REST_HEIGHT * 1e5).astype("<i4"), axis=0)
    return hashlib.sha256(xyz.tobytes()).hexdigest()


def nearest(x, y):
    d1 = cKDTree(x).query(y)[0].mean()
    d2 = cKDTree(y).query(x)[0].mean()
    return float(.5 * (d1 + d2) / REST_HEIGHT)


def export(source, output):
    """Keep the two mesh-only directories separate from all reference arrays."""
    output.mkdir(parents=True, exist_ok=False)
    report = []
    development = {}
    for group in ("dev", "test"):
        dest = output / group
        dest.mkdir()
        for uid, digest, row in examples(source, group):
            v, _, _ = canonical(row["vertices"])
            f = row["faces"]
            path = dest / f"{uid}.glb"
            export_mesh(v, f, path)
            note = {
                "model": uid, "group": group, "asset": digest, "vertices": len(v), "faces": len(f),
                "positions": geometry_hash(v), "glb": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            if group == "dev":
                development[uid] = v
            else:
                distance, closest = min((nearest(x, v), name) for name, x in development.items())
                note["nearest_development_model"] = closest
                note["distance_to_development"] = distance
            report.append(note)
    with (output / "geometry.jsonl").open("x") as file:
        for row in report:
            file.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.source, args.output)
