"""Pure-NumPy 3D skeletal kinematics, automatic LBS skinning, rigid-bone IK projection, and spline upsampling.

Zero external dependencies beyond NumPy — runs identically locally, on Modal, and inside
Halo's frozen Docker rerun container with no pip installs.
"""
from __future__ import annotations

import numpy as np


def topological_order(parents: np.ndarray) -> tuple[list[int], bool]:
    """Return parent-before-child topological ordering and whether the graph is a valid single-root tree."""
    n = len(parents)
    if n == 0:
        return [], False
    roots = [i for i in range(n) if parents[i] < 0]
    children: list[list[int]] = [[] for _ in range(n)]
    for i, p in enumerate(parents):
        if p >= 0:
            if p >= n or p == i:
                return [], False
            children[int(p)].append(i)
    order: list[int] = []
    visited = np.zeros(n, dtype=bool)
    queue = list(roots)
    while queue:
        u = queue.pop(0)
        if visited[u]:
            return [], False
        visited[u] = True
        order.append(u)
        queue.extend(children[u])
    is_valid_tree = len(roots) == 1 and len(order) == n
    return order, is_valid_tree


def compute_bone_lengths(positions: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """For each joint i with parent p >= 0, Euclidean length ||pos[i] - pos[p]|| (0 for roots)."""
    p = np.asarray(positions, dtype=np.float64)
    lens = np.zeros(len(parents), dtype=np.float64)
    for i, par in enumerate(parents):
        if par >= 0:
            lens[i] = float(np.linalg.norm(p[i] - p[int(par)]))
    return lens


def rotation_between_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimal 3x3 rotation matrix mapping unit vector a -> unit vector b (Rodrigues)."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return np.eye(3, dtype=np.float64)
    u = a / na
    v = b / nb
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if dot > 1.0 - 1e-8:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-8:
        # 180-degree rotation around any axis orthogonal to u
        ortho = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(u, ortho)
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        return -np.eye(3) + 2.0 * np.outer(axis, axis)
    c = np.cross(u, v)
    s = float(np.linalg.norm(c))
    K = np.array([
        [0.0, -c[2], c[1]],
        [c[2], 0.0, -c[0]],
        [-c[1], c[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3) + K + (K @ K) * ((1.0 - dot) / max(s * s, 1e-12))


def project_rigid_bone_lengths(
    rest_pos: np.ndarray,
    target_pos: np.ndarray,
    parents: np.ndarray,
    contacts: list[int] | None = None,
    floor_z: float = 0.0,
) -> np.ndarray:
    """Project raw predicted 3D joint positions onto exact rigid rest-pose bone lengths.

    Walks top-down from root preserving predicted bone directions, then optionally
    grounds contacts so stance feet land cleanly on floor_z without penetrating.
    """
    order, ok = topological_order(parents)
    if not ok:
        return np.asarray(target_pos, dtype=np.float64).copy()
    rest = np.asarray(rest_pos, dtype=np.float64)
    tgt = np.asarray(target_pos, dtype=np.float64)
    out = np.empty_like(tgt)
    rest_lens = compute_bone_lengths(rest, parents)
    for i in order:
        p = int(parents[i])
        if p < 0:
            out[i] = tgt[i]
        else:
            d = tgt[i] - tgt[p]
            dn = float(np.linalg.norm(d))
            if dn < 1e-6:
                d = rest[i] - rest[p]
                dn = max(float(np.linalg.norm(d)), 1e-6)
            out[i] = out[p] + (d / dn) * rest_lens[i]

    # Ground contact adjustment: shift root Z up if any contact penetrates floor
    if contacts:
        min_c = min(float(out[c, 2]) for c in contacts if 0 <= c < len(out))
        if min_c < floor_z:
            out[:, 2] += floor_z - min_c
    return out


def compute_bone_transforms(
    rest_pos: np.ndarray,
    posed_pos: np.ndarray,
    parents: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-space bone transform (R_b, t_b) per joint for Linear Blend Skinning.

    For each joint j: x_posed = R[j] @ (x_rest - rest_pos[j]) + posed_pos[j].
    Uses hierarchical swing rotation derived from child bone directions (or parent->self for leaf bones).
    Returns:
      R: (J, 3, 3) rotation matrices
      t: (J, 3) translation offsets so x_posed = R @ x_rest + t
    """
    J = len(parents)
    order, ok = topological_order(parents)
    R = np.repeat(np.eye(3, dtype=np.float64)[None], J, axis=0)
    if not ok:
        t = posed_pos - rest_pos
        return R, t

    children: list[list[int]] = [[] for _ in range(J)]
    for i, p in enumerate(parents):
        if p >= 0:
            children[int(p)].append(i)

    for i in order:
        p = int(parents[i])
        R_parent = R[p] if p >= 0 else np.eye(3, dtype=np.float64)
        ch = children[i]
        if len(ch) == 1:
            c = ch[0]
            v_rest = R_parent @ (rest_pos[c] - rest_pos[i])
            v_pose = posed_pos[c] - posed_pos[i]
            R[i] = rotation_between_vectors(v_rest, v_pose) @ R_parent
        elif len(ch) >= 2:
            # Kabsch / Procrustes fit across all children of a hub (hips, chest, shoulders)
            A = np.stack([R_parent @ (rest_pos[c] - rest_pos[i]) for c in ch], axis=0)
            B = np.stack([posed_pos[c] - posed_pos[i] for c in ch], axis=0)
            # Weight normalized directions equally so short bones still contribute cleanly
            An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-6)
            Bn = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-6)
            H = An.T @ Bn
            U, _, Vt = np.linalg.svd(H)
            dR = Vt.T @ U.T
            if np.linalg.det(dR) < 0:
                Vt[-1, :] *= -1.0
                dR = Vt.T @ U.T
            R[i] = dR @ R_parent
        else:
            # Leaf joint inherits parent bone's swing from parent->self
            if p >= 0:
                v_rest = R_parent @ (rest_pos[i] - rest_pos[p])
                v_pose = posed_pos[i] - posed_pos[p]
                R[i] = rotation_between_vectors(v_rest, v_pose) @ R_parent
            else:
                R[i] = R_parent

    # t[i] = posed_pos[i] - R[i] @ rest_pos[i]
    t = posed_pos - np.einsum("jik,jk->ji", R, rest_pos)
    return R, t


def compute_proximity_skinning_weights(
    vertices: np.ndarray,
    rest_pos: np.ndarray,
    parents: np.ndarray,
    stiffness: np.ndarray | None = None,
    top_k: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic distance-to-bone-segment LBS weights (V, top_k) modulated by per-joint stiffness.

    Each vertex binds to its nearest bone segments (parent -> child) with inverse-distance power
    modulated by the VLM's predicted stiffness [0..1] (higher stiffness = sharper rigid attachment).
    """
    V = np.asarray(vertices, dtype=np.float64)
    P = np.asarray(rest_pos, dtype=np.float64)
    J = len(parents)
    if J == 0 or len(V) == 0:
        return np.zeros((len(V), 1), dtype=np.int64), np.ones((len(V), 1), dtype=np.float64)

    # Represent each joint j as a capsule segment from parent(j)->j (or point for root)
    stiff = np.full(J, 0.5, dtype=np.float64) if stiffness is None else np.clip(np.asarray(stiffness, float), 0.0, 1.0)
    # Compute distance^2 from every vertex to every joint's bone segment
    dists = np.empty((len(V), J), dtype=np.float64)
    char_scale = max(float(P[:, 2].max() - P[:, 2].min()), 100.0)
    eps = 0.005 * char_scale

    for j in range(J):
        par = int(parents[j])
        if par < 0:
            diff = V - P[j]
            dists[:, j] = np.sqrt(np.sum(diff * diff, axis=1) + eps * eps)
        else:
            a = P[par]
            b = P[j]
            ab = b - a
            ab2 = float(np.dot(ab, ab))
            if ab2 < 1e-8:
                diff = V - a
                dists[:, j] = np.sqrt(np.sum(diff * diff, axis=1) + eps * eps)
            else:
                proj = np.clip(((V - a) @ ab) / ab2, 0.0, 1.0)
                closest = a + np.outer(proj, ab)
                diff = V - closest
                # Attribute bone segment weight to the parent joint (which rotates the segment!)
                dists[:, j] = np.sqrt(np.sum(diff * diff, axis=1) + eps * eps)

    # Map segment j's influence to its driving joint (parent if par >= 0 else j)
    # Wait: for cleaner weighting, aggregate per driving joint using min distance across its outgoing segments
    joint_dists = np.full((len(V), J), np.inf, dtype=np.float64)
    has_child = np.zeros(J, dtype=bool)
    for j in range(J):
        par = int(parents[j])
        if par >= 0:
            has_child[par] = True
            joint_dists[:, par] = np.minimum(joint_dists[:, par], dists[:, j])
    for j in range(J):
        if not has_child[j]:
            # Leaf bone influences vertices near the tip itself
            diff = V - P[j]
            joint_dists[:, j] = np.sqrt(np.sum(diff * diff, axis=1) + eps * eps)

    # Sharpness exponent controlled by stiffness: stiff=0 -> p=2.5 (soft), stiff=1 -> p=7.0 (rigid)
    power = 2.5 + 4.5 * stiff[None, :]
    norm_d = joint_dists / (0.08 * char_scale)
    raw_w = 1.0 / np.power(np.maximum(norm_d, 1e-4), power)

    k = min(top_k, J)
    idx = np.argpartition(-raw_w, kth=k - 1, axis=1)[:, :k]
    w = np.take_along_axis(raw_w, idx, axis=1)
    w_sum = np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    w = w / w_sum
    return idx.astype(np.int64), w.astype(np.float64)


def skin_vertices_lbs(
    vertices: np.ndarray,
    skin_idx: np.ndarray,
    skin_weights: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Apply Linear Blend Skinning to vertices (V, 3) using sparse top-K indices (V, K) and weights (V, K)."""
    V = np.asarray(vertices, dtype=np.float64)
    # Blend affine matrices per vertex: M_v = sum_k w_vk * [R_j | t_j]
    R_sel = R[skin_idx]  # (V, K, 3, 3)
    t_sel = t[skin_idx]  # (V, K, 3)
    w = skin_weights[:, :, None]  # (V, K, 1)
    R_blend = np.sum(R_sel * w[:, :, :, None], axis=1)  # (V, 3, 3)
    t_blend = np.sum(t_sel * w, axis=1)                 # (V, 3)
    return np.einsum("vij,vj->vi", R_blend, V) + t_blend


def skin_vertices_sparse_csr(
    vertices: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    vals: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Exact LBS directly from Articulation-XL2.0 COO sparse skinning arrays."""
    V = np.asarray(vertices, dtype=np.float64)
    out = np.zeros_like(V)
    # Compute transformed vertex contribution per non-zero weight entry
    v_sel = V[rows]             # (nnz, 3)
    R_sel = R[cols]             # (nnz, 3, 3)
    t_sel = t[cols]             # (nnz, 3)
    contrib = (np.einsum("nij,nj->ni", R_sel, v_sel) + t_sel) * vals[:, None]
    np.add.at(out, rows, contrib)
    return out


def interpolate_keyframes_catmull_rom(
    keyframe_pos: np.ndarray,
    keyframe_t: np.ndarray,
    num_frames: int,
    loop: bool = True,
) -> np.ndarray:
    """Smooth Catmull-Rom interpolation of (K, J, 3) keyframe trajectories to (num_frames, J, 3)."""
    P = np.asarray(keyframe_pos, dtype=np.float64)
    K = len(P)
    if K == 1 or num_frames <= 1:
        return np.repeat(P[:1], max(num_frames, 1), axis=0)
    ts = np.asarray(keyframe_t, dtype=np.float64)
    out_t = np.linspace(ts[0], ts[-1], num_frames, endpoint=not loop)
    out = np.empty((num_frames, P.shape[1], 3), dtype=np.float64)
    for fi, tv in enumerate(out_t):
        seg = int(np.searchsorted(ts, tv, side="right")) - 1
        seg = max(0, min(K - 2, seg))
        dt = max(float(ts[seg + 1] - ts[seg]), 1e-9)
        u = float(np.clip((tv - ts[seg]) / dt, 0.0, 1.0))
        if loop:
            p0 = P[(seg - 1) % (K - 1)]
            p1 = P[seg]
            p2 = P[seg + 1]
            p3 = P[(seg + 2) % (K - 1)]
        else:
            p0 = P[max(0, seg - 1)]
            p1 = P[seg]
            p2 = P[seg + 1]
            p3 = P[min(K - 1, seg + 2)]
        u2 = u * u
        u3 = u2 * u
        out[fi] = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * u
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3
        )
    return out
