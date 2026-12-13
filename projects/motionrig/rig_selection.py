"""Independent matched cohorts for learning a correction from simulated motion.

Use only canonical rest positions for admission. Exact 3D nearest-neighbour
comparisons after folding the lateral coordinate also catch x reflections.
No mesh in the original 278 is eligible. Additional arms and hyperparameters
can use the development and training groups only.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .bare_mesh import export_mesh
from .rignet_data import indexed
from .rignet_mesh import canonical, geometry_hash
from .schema import REST_HEIGHT

logger = logging.getLogger(__name__)
SIZES = {"train": 768, "validation": 96, "unseen": 256}
LIMIT = .010
POOL = 1392
CONFIRMATION = 256


def geometry(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        vertices = canonical(z["vertices"].astype("f"))[0]
        return vertices, z["faces"].astype(np.int64)


def key(uid):
    return hashlib.sha256(f"motionrig/rig-prior/01/{uid}".encode()).hexdigest()


def folded(x):
    v = np.unique(x.astype(float), axis=0)
    v -= (v.min(0) + v.max(0)) * .5
    v[:, 0] = np.abs(v[:, 0])
    return v / REST_HEIGHT


def axis_bound(x, low, high):
    """Mean distance outside each box, lower bounding the corresponding mean closest point distance."""
    result = np.zeros(len(low))
    for k in range(3):
        a = np.sort(x[:, k])
        sums = np.r_[0., np.cumsum(a)]
        left, right = np.searchsorted(a, [low[:, k], high[:, k]])
        deviation = left * low[:, k] - sums[left] + sums[-1] - sums[right] - (len(x) - right) * high[:, k]
        result = np.maximum(result, deviation)
    return result / len(x)


def _init(points):
    global _TREES
    _TREES = [cKDTree(x) for x in points]


def close_pairs(job):
    """The two partial directed sums are themselves a lower bound on the full test."""
    i, candidates = job
    x = _TREES[i]
    result = []
    for j in candidates:
        y = _TREES[j]
        part = y.query(x.data[::6])[0].sum() / x.n
        if part < 2 * LIMIT:
            part += x.query(y.data[::6])[0].sum() / y.n
        if part >= 2 * LIMIT:
            continue
        distance = .5 * (y.query(x.data)[0].mean() + x.query(y.data)[0].mean())
        if distance < LIMIT:
            result.append((int(j), float(distance)))
    return i, result


def select(points, reserved, workers):
    """Resolve conflicts by fixed hash order before observing any rig or action."""
    low = np.array([x.min(0) for x in points])
    high = np.array([x.max(0) for x in points])
    bound = np.stack([axis_bound(x, low, high) for x in points])
    jobs = [(i, np.where((bound[i, :i] + bound[:i, i]) < 2 * LIMIT + 1.e-12)[0]) for i in range(reserved, len(points))]
    logger.info("Screening %d pairs left after exact box bound", sum(len(row) for _, row in jobs))
    accepted = set(range(reserved))
    excluded = {}
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(points,)) as executor:
        for i, conflicts in executor.map(close_pairs, jobs):
            found = [(v, j) for j, v in conflicts if j in accepted]
            if found:
                excluded[i] = min(found)
            else:
                accepted.add(i)
            if (i - reserved + 1) % 100 == 0:
                logger.info("Screened %d candidates", i - reserved + 1)
    return sorted(i for i in accepted if i >= reserved), excluded


def partition(files, test, confirmation=False):
    """Reserve every earlier screen candidate, including the rejected ones, for replication."""
    previous = test + sorted(set(files) - set(test), key=int)[:8]
    pool = sorted(set(files) - set(previous), key=key)
    if confirmation:
        return previous + pool[:POOL], pool[POOL:POOL + 384], {"confirmation": CONFIRMATION}
    return previous, pool[:POOL], SIZES


def prepare(folder, output, workers, *, confirmation=False):
    output.mkdir(parents=True, exist_ok=False)
    with indexed(folder) as (archive, files, test):
        previous, candidates, sizes = partition(files, test, confirmation)
        names = previous + candidates
        points = [folded(geometry(archive.read(files[uid]))[0]) for uid in names]
        accepted, excluded = select(points, len(previous), workers)
        if len(accepted) < sum(sizes.values()):
            raise ValueError(f"Not enough independent subjects ({len(accepted)})")
        report = {
            "limit": LIMIT, "reserved": previous, "screened": len(candidates),
            "conflicts": [
                {"model": names[i], "other": names[j], "folded_distance": d} for i, (d, j) in excluded.items()
            ],
        }
        (output / "separation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        with (output / "geometry.jsonl").open("x") as rows:
            iterator = iter(accepted)
            for group, size in sizes.items():
                dest = output / group
                dest.mkdir()
                for _ in range(size):
                    uid = names[next(iterator)]
                    data = archive.read(files[uid])
                    x, f = geometry(data)
                    path = dest / (uid + ".glb")
                    export_mesh(x, f, path)
                    row = {
                        "model": uid, "group": group, "asset": hashlib.sha256(data).hexdigest(),
                        "positions": geometry_hash(x), "glb": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "vertices": len(x), "faces": len(f),
                    }
                    print(json.dumps(row), file=rows, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--confirmation", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    prepare(args.source, args.output, args.workers, confirmation=args.confirmation)
