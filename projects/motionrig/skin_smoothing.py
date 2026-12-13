"""Smooth sharp weight changes across the whole skin while preserving the fitted motion."""

from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation

from .kinematics import topological_order
from .motion_skinning import bind_translations
from .video_fit import Animation, shared_vertices


def _probes(motion, parents, bone):
    """Isolate a joint at peak flexion, then test a deeper bend and a cone around its axis."""
    parent = parents[bone]
    relative = motion.rotations[:, parent].transpose(0, 2, 1) @ motion.rotations[:, bone]
    vectors = Rotation.from_matrix(relative).as_rotvec()
    magnitudes = np.linalg.norm(vectors, axis=1)
    if magnitudes.max() < np.deg2rad(10):
        return None
    peak = vectors[magnitudes.argmax()]
    axis = motion.pivots[bone] - motion.pivots[parent]
    children = np.flatnonzero(parents == bone)
    if len(children) == 1:
        axis = motion.pivots[children[0]] - motion.pivots[bone]
    axis = axis / max(1e-10, np.linalg.norm(axis))
    stress = peak * min(1.8, np.deg2rad(115) / magnitudes.max())
    cone = Rotation.from_rotvec(np.deg2rad([0, -30, 30])[:, None] * axis).apply(stress)
    return Rotation.from_rotvec(np.vstack([peak, cone])).as_matrix()


def _edges(faces):
    pairs = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, labels, counts = np.unique(np.sort(pairs, axis=1), axis=0, return_inverse=True, return_counts=True)
    # Dihedrals exist only at manifold edges. Boundary edges still contribute to strain.
    owners = np.argsort(labels.ravel(), kind="stable") // 3
    first = np.cumsum(counts)[counts == 2] - 2
    return edges, owners[first], owners[first + 1]


def _bend_loss(x, tri, parents, order, motion, seed, active, rows, scale, device):
    """Pack local patches for isolated joint bends into one bank of probes."""
    subtrees = np.eye(len(parents), dtype=bool)
    for bone in reversed(order[1:]):
        subtrees[parents[bone]] |= subtrees[bone]
    inverse = np.full(len(x), -1, dtype=int)
    inverse[rows] = np.arange(len(rows))
    patch = tri[active[tri].any(1)]
    pieces = []
    count = 0
    for bone in order[1:]:
        probes = _probes(motion, parents, bone)
        if probes is None:
            continue
        influence = seed[:, subtrees[bone]].sum(1)[patch]
        faces = patch[(influence.max(1) > 0.018) & (influence.min(1) < 0.982)]
        if not len(faces):
            continue
        ids, mapping = np.unique(faces, return_inverse=True)
        local = (x[ids] - motion.pivots[bone]) / scale
        pieces.append((inverse[ids], np.full(len(ids), bone), mapping.reshape(faces.shape) + count, local, probes))
        count += len(ids)
    if not pieces:
        return lambda weights: 0.0

    def tensor(a):
        return torch.as_tensor(a, device=device, dtype=torch.float32)

    def index(a):
        return torch.as_tensor(a, device=device, dtype=torch.long)

    points, bones, faces, positions, rotations = zip(*pieces, strict=True)
    vertex, joint = index(np.concatenate(points)), index(np.concatenate(bones))
    faces = np.concatenate(faces)
    a, b, c = index(faces).T
    edges, first, second = _edges(faces)
    left, right = index(edges).T
    fa, fb = index(np.stack([first, second]))
    group = index(np.repeat(np.arange(len(positions)), list(map(len, positions))))
    rest = tensor(np.concatenate(positions))
    turns = np.asarray(rotations) - np.eye(3)
    delta = tensor(np.concatenate([p @ r.transpose(0, 2, 1) for p, r in zip(positions, turns, strict=True)], axis=1))
    membership = tensor(subtrees)

    def normals(y):
        return torch.linalg.cross(y[..., b, :] - y[..., a, :], y[..., c, :] - y[..., a, :])

    def creases(n):
        unit = F.normalize(n, dim=-1, eps=1e-6)
        return (unit[..., fa, :] - unit[..., fb, :]).norm(dim=-1)

    normal = normals(rest)
    normal_delta = torch.einsum("ftij,fj->tfi", tensor(turns)[group[a]], normal)
    area2 = normal.square().sum(-1).clamp_min(1e-7)
    rest_crease = creases(normal)
    lengths = (rest[left] - rest[right]).norm(dim=-1)

    def risk(weights):
        # Rotating a single joint carries its entire subtree with it.
        influence = (weights @ membership.T)[vertex, joint]
        y = rest + influence[:, None] * delta
        n = normals(y)
        # Edge lengths alone cannot distinguish an inverted face from a healthy one.
        reference = normal + ((influence[a] + influence[b] + influence[c]) / 3)[:, None] * normal_delta
        signed = (n * reference).sum(-1) / area2
        error = ((y[:, left] - y[:, right]).norm(dim=-1) - lengths) / lengths.clamp_min(0.1)
        loss = 70 * (0.16 - signed).relu().square().mean()
        if len(first):
            bend = creases(n) - rest_crease
            loss = loss + 1.5 * (bend - 0.04).relu().square().mean() + 18 * (bend - 0.43).relu().pow(4).mean()
        return loss + 0.08 * error.square().mean() + 8 * (error.abs() - 0.43).relu().square().mean()

    return risk


def _diffuse(weights, active, edges, lengths, scale):
    """A smooth warm start lets the optimizer escape folded local minima."""
    graph = csr_matrix((1 / np.maximum(lengths, 0.27 * scale), edges.T), shape=(len(weights),) * 2)
    graph += graph.T
    avg = graph.multiply(1 / np.asarray(graph.sum(1)).clip(min=1e-10)).tocsr()
    seed = weights.copy()
    for _ in range(44):
        seed[active] += 0.65 * ((avg @ seed)[active] - seed[active])
    return seed


def _optimize(x, tri, parents, order, motion, weights, edges, lengths, limits, active, steps, device):
    scale = np.median(lengths)
    seed = _diffuse(weights, active, edges, lengths, scale)
    include = active[edges].any(1)
    rows, mapping = np.unique(edges[include], return_inverse=True)
    movable = active[rows]
    ids = motion.indices[rows].astype(np.int64, copy=True)
    # A rigid assignment may not have a slot for a neighbour. Retain nonzero
    # influences, merging duplicate indices and using only the freed slots.
    used = np.zeros((len(rows), len(parents)), dtype=bool)
    for col in range(ids.shape[1]):
        keep = (motion.weights[rows, col] > 0) & ~used[np.arange(len(rows)), ids[:, col]]
        ids[~keep, col] = -1
        used[np.flatnonzero(keep), ids[keep, col]] = True
    for col in range(ids.shape[1]):
        free = ids[:, col] < 0
        choices = np.where(used[free], -1.0, seed[rows[free]])
        ids[free, col] = choices.argmax(1)
        used[free, ids[free, col]] = True
    start = np.take_along_axis(seed[rows], ids, axis=1)
    start /= start.sum(1, keepdims=True).clip(min=1e-8)
    frames = np.unique(np.linspace(0, len(motion.roots) - 1, min(9, len(motion.roots))).round().astype(int))
    rot = motion.rotations[frames]
    offsets = bind_translations(motion.pivots, parents, rot, motion.roots[frames])

    def tracks(indices):
        return np.einsum("fvkij,vj->fvki", rot[:, indices], x[rows]) + offsets[:, indices]

    def tensor(data):
        return torch.as_tensor(data, dtype=torch.float32, device=device)

    target = (tracks(motion.indices[rows]) * motion.weights[rows, :, None]).sum(2)
    driver = tensor((tracks(ids) - target[:, :, None]) / scale)
    target = tensor(target / scale)
    left, right = torch.as_tensor(mapping.reshape(-1, 2), dtype=torch.long, device=device).T
    rest = tensor(lengths[include] / scale)
    limit = tensor(limits[include])
    support = torch.as_tensor(ids, dtype=torch.long, device=device)
    allowed = tensor(movable[:, None])
    prior = tensor(start)
    absent = prior == 0
    logits = prior.clamp_min(0.0003).log().requires_grad_()
    optimizer = torch.optim.Adam([logits], lr=0.09)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    risk = _bend_loss(x, tri, parents, order, motion, seed, active, rows, scale, device)

    def field():
        # Empty slots must not pick up bones from disconnected pieces of the mesh.
        mass = prior + allowed * (logits.masked_fill(absent, -torch.inf).softmax(-1) - prior)
        dense = mass.new_zeros((len(rows), len(parents))).scatter_add(1, support, mass)
        return mass, dense

    for _ in range(steps):
        optimizer.zero_grad()
        mass, dense = field()
        change = (driver * mass[..., None]).sum(2)
        posed = target + change
        err = ((posed[:, left] - posed[:, right]).norm(dim=-1) - rest) / rest.clamp_min(0.2)
        strain = (
            (err.square() + 0.004**2).sqrt()
            + 0.4 * err.square()
            + 10 * (err.abs() - 0.32).relu().square()
            + 2 * (err.abs() - 0.035).relu()
        ).mean()
        jump = 0.5 * (dense[left] - dense[right]).abs().sum(1)
        loss = 0.4 * risk(dense) + strain + 0.035 * change.square().sum(2).mean()
        loss = loss + 280 * (jump - limit).relu().square().mean() + 0.023 * (jump / limit).square().mean()
        loss.backward()
        optimizer.step()
        decay.step()
    with torch.no_grad():
        result = field()[1].cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite skin smoothing objective")
    weights[rows[movable]] = result[movable]


def _limit_jumps(weights, edges, limits, pinned, slots):
    """Diffuse excess total variation. Recheck the sparse result after *each* step."""
    left, right = edges.T
    movable = ~(pinned[left] & pinned[right])
    use = movable
    for step in range(128):
        rows = np.flatnonzero(use)
        distance = 0.5 * np.abs(weights[left[rows]] - weights[right[rows]]).sum(1)
        excess = distance > limits[rows] + 0.00025
        if not excess.any():
            break
        selected = rows[excess]
        src, dst = left[selected], right[selected]
        fraction = 1 - limits[selected] / distance[excess]
        degree = np.bincount(np.r_[src, dst], np.tile(fraction, 2), minlength=len(weights))
        update = np.flatnonzero((degree > 0) & ~pinned)
        # A pinned endpoint may supply weight but cannot move towards its neighbour.
        rate = fraction * np.where(pinned[src] | pinned[dst], 1.0, 0.53)
        graph = csr_matrix((rate, (src, dst)), shape=(len(weights),) * 2)
        graph += graph.T
        local = graph[update]
        total = np.asarray(local.sum(1))
        delta = local @ weights - total * weights[update]
        # Clamp the total neighbour contribution to one even if all neighbours are pinned.
        trial = weights[update] + delta * np.minimum(1.22 / np.maximum(1.1, degree[update, None]), 1 / total)
        # Project the nonnegative distribution onto the simplex on its best support.
        ids = np.argpartition(-trial, slots - 1, axis=1)[:, :slots]
        mass = np.take_along_axis(trial, ids, axis=1)
        # A float32 softmax can sum to just above one. Splitting that negative
        # remainder across the slots would assign negative mass to unused bones.
        mass = np.maximum(mass, 0)
        total = mass.sum(1, keepdims=True)
        mass += np.maximum(1 - total, 0) / slots
        mass /= np.maximum(total, 1)
        weights[update] = 0
        weights[update[:, None], ids] = mass
        if step < 14 or step % 15 == 14:
            use = movable & ((degree[left] > 0) | (degree[right] > 0))


def smooth_skin(
    vertices, faces, parents, motion: Animation, *, device="cpu", locked=None, steps=210, threshold=0.25
) -> Animation:
    """Fair complete bone distributions on the surface before four-influence export.

    The threshold is the fraction of mass that changes bone across an edge. Short
    edges get a tighter target. Use all mesh edges, even on static joints and
    between siblings. Only the skin can change. Supplying a contact mask pins
    those vertices and their exact UV copies. Incompatible constraints are reported.
    """
    vertices, faces, parents = map(np.asarray, (vertices, faces, parents))
    order, valid = topological_order(parents)
    if not valid or not len(motion.rotations) or steps < 1 or not 0 < threshold < 1:
        raise ValueError("Expected a rooted tree, poses, positive steps and a threshold in (0, 1)")
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not np.issubdtype(faces.dtype, np.integer)
        or np.any((faces < 0) | (faces >= len(vertices)))
    ):
        raise ValueError("Expected vertices and indexed triangles")
    if (
        motion.indices.shape != motion.weights.shape
        or motion.indices.ndim != 2
        or not 1 <= motion.weights.shape[1] <= 4
        or len(motion.weights) != len(vertices)
        or not np.issubdtype(motion.indices.dtype, np.integer)
        or np.any((motion.indices < 0) | (motion.indices >= len(parents)))
    ):
        raise ValueError("Expected one to four valid influences per vertex")
    if (
        not np.isfinite(motion.weights).all()
        or (motion.weights < 0).any()
        or not np.allclose(motion.weights.sum(1), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("Expected finite normalized skin weights")
    if (
        motion.pivots.shape != (len(parents), 3)
        or motion.rotations.shape != (len(motion.roots), len(parents), 3, 3)
        or motion.roots.shape != (len(motion.rotations), 3)
        or not all(np.isfinite(a).all() for a in (vertices, motion.pivots, motion.rotations, motion.roots))
    ):
        raise ValueError("Expected finite mesh and joint transforms")
    x, tri, compact, inverse = shared_vertices(vertices.astype(float), faces, motion)
    pinned = np.zeros(len(x), dtype=bool)
    if locked is not None:
        if np.shape(locked) != (len(vertices),) or np.asarray(locked).dtype != np.bool_:
            raise ValueError("Expected a boolean contact mask with one entry per vertex")
        locked = np.asarray(locked)
        pinned[inverse[locked]] = True
        # A contact can be marked on a copy other than the lexicographic representative.
        compact.indices[inverse[locked]] = motion.indices[locked]
        compact.weights[inverse[locked]] = motion.weights[locked]
    dense = np.zeros((len(x), len(parents)), dtype=np.float64)
    np.add.at(dense, (np.arange(len(x))[:, None], compact.indices), compact.weights)
    if locked is not None:
        contacts = np.zeros((int(locked.sum()), len(parents)))
        np.add.at(contacts, (np.arange(len(contacts))[:, None], motion.indices[locked]), motion.weights[locked])
        if not np.allclose(dense[inverse[locked]], contacts, atol=1e-6, rtol=0):
            raise ValueError("Conflicting locked weights on coincident vertices")
    # A one-joint mesh is already rigid. Exclude collapsed triangles from bend normals.
    raw_edges = _edges(tri)[0]
    edges = raw_edges[raw_edges[:, 0] != raw_edges[:, 1]]
    tri = tri[(np.diff(np.sort(tri, axis=1), axis=1) != 0).all(1)]
    if not len(edges) or len(parents) < 2:
        return replace(motion, indices=compact.indices[inverse], weights=compact.weights[inverse])
    left, right = edges.T
    lengths = np.linalg.norm(x[left] - x[right], axis=1)
    size = np.minimum(1, lengths / np.median(lengths))
    limits = 0.912 * threshold * size.clip(min=0.24)
    jump = 0.5 * np.abs(dense[left] - dense[right]).sum(1)
    active = np.zeros(len(x), dtype=bool)
    active[edges[jump > 1.14 * limits]] = True
    for _ in range(3):
        active[edges[active[edges].any(1)]] = True
    active &= ~pinned
    if not active.any() and np.all(jump <= threshold):
        return replace(motion, indices=compact.indices[inverse], weights=compact.weights[inverse])
    initial = dense.copy()
    slots = min(4, len(parents))
    width = max(motion.indices.shape[1], slots)
    pad = ((0, 0), (0, width - compact.weights.shape[1]))
    if width != compact.weights.shape[1]:
        compact = replace(compact, indices=np.pad(compact.indices, pad), weights=np.pad(compact.weights, pad))
    if active.any():
        # Repeated padding ids must not compete in the softmax.
        slim = compact
        if width > slots:
            slim = replace(compact, indices=np.broadcast_to(np.arange(slots), dense.shape), weights=dense.copy())
        _optimize(x, tri, parents, order, slim, dense, edges, lengths, limits, active, steps, device)
    _limit_jumps(dense, edges, threshold * 0.992 * (0.19 + 0.81 * size), pinned, slots)
    remaining = 0.5 * np.abs(dense[left] - dense[right]).sum(1)
    if np.any(remaining > threshold + 1e-6):
        warnings.warn(
            f"{int((remaining > threshold + 1e-6).sum())} weight jumps remain above the requested limit "
            "after contact and support constraints",
            RuntimeWarning,
            stacklevel=2,
        )

    changed = np.flatnonzero(np.any(dense != initial, axis=1))
    strongest = np.argsort(-dense[changed], axis=1, kind="stable")[:, :slots]
    values = np.take_along_axis(dense[changed], strongest, axis=1).clip(min=0)
    weights = compact.weights.astype(float, copy=True)
    ids = compact.indices.copy()
    ids[changed, :slots] = strongest
    weights[changed] = 0
    weights[changed, :slots] = values / values.sum(1, keepdims=True)
    return replace(motion, indices=ids[inverse], weights=weights[inverse])
