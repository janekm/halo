"""Use sparse surface motion to remove redundant links and recover missing articulations."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist

from .capture_fit import _rotation_vectors, fit_capture, subtree_weights
from .kinematics import topological_order
from .motion_skinning import bind_translations
from .pivot_fit import calibrate_motion
from .video_fit import shared_vertices


def collapse(parents, skin, keep):
    """Reparent children and transfer all skin mass to the closest retained ancestor."""
    order, valid = topological_order(parents)
    if not valid or keep.dtype != bool or keep.shape != parents.shape or not keep[order[0]]:
        raise ValueError("Expected a tree and a mask preserving its root")
    retained = np.flatnonzero(keep)
    remap = np.full(len(parents), -1)
    remap[retained] = np.arange(len(retained))
    for j in order:
        if not keep[j]:
            remap[j] = remap[parents[j]]
    weights = np.zeros((len(skin.indices), len(retained)))
    np.add.at(weights, (np.arange(len(weights))[:, None], remap[skin.indices]), skin.weights)
    indices = np.argsort(-weights, axis=1, kind="stable")[:, :4]
    reduced = np.where(parents[retained] < 0, -1, remap[parents[retained]])
    return reduced, replace(
        skin, pivots=skin.pivots[retained], rotations=skin.rotations[:, retained], indices=indices,
        weights=np.take_along_axis(weights, indices, axis=1),
    )


def active_links(vertices, parents, skin, markers, tracks):
    """Low activity counts only with at least two marker equivalents on both sides."""
    motion = fit_capture(vertices, parents, skin, markers, tracks)
    rot = motion.rotations
    rms = np.ones(len(parents))
    children = np.flatnonzero(parents >= 0)
    if not len(children):
        return np.ones(len(parents), dtype=bool)
    relative = rot[:, children] @ rot[:, parents[children]].swapaxes(-1, -2)
    rms[children] = np.sqrt(np.mean(np.linalg.norm(_rotation_vectors(relative), axis=2) ** 2, axis=0))
    median = np.median(rms[children])
    if median < 1e-5:
        return np.ones(len(parents), dtype=bool)
    _, subtree = subtree_weights(skin.indices[markers], skin.weights[markers], parents)
    mass = subtree.sum(0)
    return (rms > median * .57) | (parents < 0) | (np.minimum(mass, len(markers) - mass) < 2)


def rigid_groups(rest, tracks):
    """Complete linkage limits pairwise distance variation anywhere in a group."""
    distance = pdist(rest)
    rms = np.sqrt(np.mean([(pdist(frame) - distance) ** 2 for frame in tracks], axis=0))
    tree = linkage(rms / (.0012 + .009 * distance), method="complete")
    labels = fcluster(tree, t=1., criterion="distance")
    return sorted([np.where(labels == k)[0] for k in np.unique(labels)], key=len, reverse=True)


def rigid_fit(rest, tracks):
    """Proper least-squares rigid transforms from the measured correspondences."""
    origin, mean = rest.mean(0), tracks.mean(1)
    x, y = rest - origin, tracks - mean[:, None]
    u, _, vt = np.linalg.svd(y.swapaxes(-1, -2) @ x)
    u[:, :, -1] *= np.sign(np.linalg.det(u @ vt))[:, None]
    rotation = u @ vt
    residual = y - x @ rotation.swapaxes(-1, -2)
    return rotation, mean - rotation @ origin, np.sqrt(np.mean(np.sum(residual**2, axis=2))), np.linalg.svd(
        x, compute_uv=False,
    )


def orbit_centers(rest, tracks, rotations, offsets):
    """Test a fixed center in each parent frame without fitting child angles.

    For an observed marker z transformed back into a parent frame and its
    rest point x, the unknown hinge c must satisfy ||z-c|| = ||x-c||.
    Subtracting squares gives the linear equation (z-x)' c = (z-x)' (z+x)/2.
    The small ridge selects a nearby solution for underdetermined motions.
    """
    z = np.einsum("fjki,fjmk->jfmi", rotations, tracks[:, None] - offsets[:, :, None])
    center = rest.mean(0)
    design = z - rest
    displacement = np.sqrt((design**2).sum(3).mean((1, 2)))
    target = (((z + rest) / 2. - center) * design).sum(3)
    a = design.reshape(len(z), -1, 3)
    normal = a.swapaxes(-1, -2) @ a / a.shape[1]
    rhs = a.swapaxes(-1, -2) @ target.reshape(len(z), -1, 1) / a.shape[1]
    center = center + np.linalg.solve(normal + np.eye(3) * 1.e-8, rhs)[:, :, 0]
    lengths = np.linalg.norm(center[:, None] - rest, axis=-1)
    radius = np.sqrt(np.mean(lengths**2, axis=1))
    residual = np.linalg.norm(z - center[:, None, None], axis=3) - lengths[:, None]
    rms = np.sqrt(np.mean(residual**2, axis=(1, 2)))
    return center, radius, displacement, rms, displacement / np.maximum(.001, radius)


def candidates(vertices, parents, skin, markers, tracks):
    """Look for residual motion consistent with a missing rigid attachment."""
    size = np.ptp(vertices, axis=0).max()
    rest, target = vertices[markers] / size, tracks / size
    motion = fit_capture(vertices, parents, skin, markers, tracks)
    rotation = motion.rotations
    offset = bind_translations(motion.pivots, parents, rotation, motion.roots) / size
    weights, _ = subtree_weights(skin.indices[markers], skin.weights[markers], parents)
    groups = rigid_groups(rest, target)
    prediction = np.einsum("fjik,mk->fmji", rotation, rest) + offset[:, None]
    error = np.linalg.norm(target - np.sum(prediction * weights[None, :, :, None], axis=2), axis=2)
    residual = np.sqrt((error**2).mean(0))
    # A well-supported rigid component provides a less biased parent frame.
    used = np.zeros(len(parents), dtype=bool)
    for group in groups:
        if len(group) < 3:
            break
        rot, shift, rms, sigma = rigid_fit(rest[group], target[:, group])
        k = weights[group].mean(0).argmax()
        if used[k] or sigma[1] < .021 or rms > .0011 or weights[group, k].mean() < .5:
            continue
        used[k] = True
        rotation[:, k], offset[:, k] = rot, shift
    results = []
    for group in groups:
        if len(group) < 2:
            break
        avg = residual[group].mean()
        if avg < .0025:
            continue
        pos, radius, mag, rms, gain = orbit_centers(rest[group], target[:, group], rotation, offset)
        rank = rms + .017 * radius + .005 * np.abs(np.log((gain + .0001) / .24))
        valid = (gain > .084) & (gain < .53) & (mag > .005) & (radius < .34) & (rms < .0031) & (rms < .14 * mag)
        if not valid.any():
            continue
        k = int(np.argmin(np.where(valid, rank, np.inf)))
        if np.min(cdist(pos[k:k + 1], skin.pivots / size)) < .024:
            continue
        score = np.sqrt(len(group)) * avg / (rms[k] + .00075)
        results.append((score, k, pos[k], group))
    return sorted(results, key=lambda item: -item[0])


def attach(vertices, faces, markers, assignment, skin, count):
    """Propagate labels on a welded graph with a Euclidean bound for disconnected pieces."""
    points, triangles, _, remap = shared_vertices(vertices, faces, skin)
    edges = np.unique(np.sort(triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    s, t = edges.T
    lengths = np.linalg.norm(points[s] - points[t], axis=1)
    graph = csr_matrix((lengths, (s, t)), shape=(len(points), len(points)))
    scale = np.ptp(vertices, axis=0).max()

    def distance(mask):
        labels = remap[markers[mask]]
        geodesic = dijkstra(graph, directed=False, indices=labels, min_only=True)
        direct = cKDTree(points[labels]).query(points)[0]
        return np.minimum(geodesic, 2.2 * direct + .012 * scale)

    scores = np.zeros((len(points), count))
    for j in np.unique(assignment[assignment >= 0]):
        own, other = distance(assignment == j), distance(assignment != j)
        frac = own / (other + own + 1.e-9)
        value = np.clip((.7 - frac) / .42, 0, 1)
        scores[:, j] = value**2 * (3 - 2 * value)
    total = scores.sum(1, keepdims=True)
    dense = (scores / np.maximum(1., total))[remap]
    np.add.at(dense, (np.arange(len(vertices))[:, None], skin.indices), skin.weights * (1 - np.minimum(1., total[remap])))
    ids = np.argsort(-dense, axis=1, kind="stable")[:, :4]
    weights = np.take_along_axis(dense, ids, axis=1)
    return ids, weights / weights.sum(1, keepdims=True)


def add_branches(vertices, faces, parents, skin, markers, tracks):
    """Snap a misplaced pivot or add up to six distal links using the measured orbit."""
    pivots, tree = list(skin.pivots), list(parents)
    assignment = np.full(len(markers), -1)
    scale = np.ptp(vertices, axis=0).max()
    for score, j, center, group in candidates(vertices, parents, skin, markers, tracks):
        if score < 5 or len(group) > len(markers) * .15:
            continue
        if np.linalg.norm(np.array(pivots) / scale - center, axis=1).min() < .026:
            continue
        owner = np.bincount(skin.indices[markers[group], 0], minlength=len(parents)).argmax()
        # A descendant can make the same sphere constraint appear true in reverse.
        k = j
        while parents[k] >= 0 and k != owner:
            k = parents[k]
        if j != owner and k == owner:
            continue
        if parents[owner] == j and (skin.indices[markers, 0] == owner).sum() <= len(group) * 1.5:
            pivots[owner] = center * scale
        elif len(tree) - len(parents) < 6:
            assignment[group] = len(tree)
            tree.append(j)
            pivots.append(center * scale)
    if len(tree) > len(parents):
        ids, values = attach(vertices, faces, markers, assignment, skin, len(tree))
        new = np.concatenate([skin.rotations, skin.rotations[:, tree[len(parents):]]], axis=1)
        skin = replace(skin, rotations=new, indices=ids, weights=values)
    return np.array(tree), replace(skin, pivots=np.array(pivots))


def reconstruct(vertices, faces, parents, prior, markers, tracks):
    """Yield the fixed, pruned and final rig for ablation without access to reference joints."""
    fixed = calibrate_motion(vertices, faces, parents, prior, markers, tracks)
    yield "fixed", parents, fixed
    keep = active_links(vertices, parents, fixed, markers, tracks)
    reduced, initial = collapse(parents, prior, keep)
    pruned = calibrate_motion(vertices, faces, reduced, initial, markers, tracks)
    yield "pruned", reduced, pruned
    tree, augmented = add_branches(vertices, faces, reduced, pruned, markers, tracks)
    yield "discovered", tree, augmented
    yield "final", tree, calibrate_motion(vertices, faces, tree, augmented, markers, tracks, final=True)
