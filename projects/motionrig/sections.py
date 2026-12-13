"""Recenter predicted chains on connected cross sections of an upright rest mesh."""

import numpy as np

from .kinematics import topological_order


def _sections(vertices, faces, height):
    """Intersect straddling triangles with a plane, joining segments across welded edges."""
    above = vertices[:, 2] > height
    used = above[faces]
    triangles = faces[used.any(1) & ~used.all(1)]
    if not len(triangles):
        return []
    edges = triangles[:, [[0, 1], [1, 2], [2, 0]]]
    crossing = edges[above[edges[:, :, 0]] != above[edges[:, :, 1]]]
    unique, ids = np.unique(np.sort(crossing, axis=1), axis=0, return_inverse=True)
    a, b = vertices[unique].transpose(1, 0, 2)
    points = a[:, :2] + (b[:, :2] - a[:, :2]) * ((height - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None]
    groups = np.arange(len(points))
    for i, j in ids.reshape(-1, 2):
        if groups[i] != groups[j]:
            groups[groups == groups[j]] = groups[i]
    return [points[groups == g] for g in np.unique(groups)]


def center_chains(vertices, faces, pivots, parents):
    """Correct off-mesh joints along descending limb chains without changing topology.

    At a wrist between clothing and a hand, proximity alone is ambiguous. Predict
    the next section from the incoming link, then prefer a narrow connected contour
    near that prediction. Leave hubs, horizontal links and ambiguous sections alone.
    """
    order, valid = topological_order(parents)
    height = np.ptp(vertices[:, 2])
    if not valid or height <= 0 or pivots.shape != (len(parents), 3):
        raise ValueError("Expected a rooted skeleton and a nonempty upright mesh")
    points, index = np.unique(vertices, axis=0, return_inverse=True)
    triangles = index.reshape(-1)[faces]
    result = np.array(pivots, dtype=float)
    for j in order[1:]:
        p = parents[j]
        g = parents[p]
        drop = pivots[p, 2] - pivots[j, 2]
        if g < 0 or drop < 0.035 * height or np.count_nonzero(parents == p) != 1:
            continue
        expected = pivots[j, :2]
        previous = result[p] - result[g]
        if -previous[2] > 0.05 * height:
            projected = result[p, :2] + previous[:2] * min(drop / -previous[2], 1.5)
            expected = 0.5 * (expected + projected)
        candidates = []
        for section in _sections(points, triangles, pivots[j, 2]):
            width = np.ptp(section, axis=0)
            if width.min() < height * 0.012 or width.max() > height * 0.22:
                continue
            center = 0.5 * (section.max(0) + section.min(0))
            if np.linalg.norm(center - pivots[j, :2]) < height * 0.15:
                candidates.append((np.linalg.norm(center - expected) + 0.15 * width.max(), center))
        candidates.sort(key=lambda pair: pair[0])
        if candidates and (len(candidates) == 1 or candidates[1][0] - candidates[0][0] > 0.01 * height):
            result[j, :2] = candidates[0][1]
    return result
