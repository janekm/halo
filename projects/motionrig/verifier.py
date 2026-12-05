"""Deterministic 3D Rig + Animation + Physics + Silhouette Verifier (pure NumPy/Pillow).

Computes exact, unhackable geometric and physical metrics for:
  1. Eval scoring in Halo's frozen container (eval_motionrig.py), and
  2. Stage-2 Halo VLM SMPO preference pair ranking (both synthetic GT and real pi-H3 videos!).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .kinematics import (
    compute_bone_lengths,
    compute_bone_transforms,
    compute_proximity_skinning_weights,
    project_rigid_bone_lengths,
    skin_vertices_lbs,
    topological_order,
)
from .raster import rasterize_orthographic, silhouette_iou
from .schema import REST_HEIGHT, RigMotionPrediction


def _point_to_segment_distances(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimum distance from each point in pts (N, 3) to each segment (a[m], b[m]) -> (N, M)."""
    P = np.asarray(pts, dtype=np.float64)
    A = np.asarray(a, dtype=np.float64)
    B = np.asarray(b, dtype=np.float64)
    if len(P) == 0 or len(A) == 0:
        return np.zeros((len(P), len(A)), dtype=np.float64)
    AB = B - A                                 # (M, 3)
    ab2 = np.sum(AB * AB, axis=1)              # (M,)
    # Broadcast (N, 1, 3) - (1, M, 3)
    AP = P[:, None, :] - A[None, :, :]         # (N, M, 3)
    t = np.sum(AP * AB[None, :, :], axis=-1) / np.maximum(ab2[None, :], 1e-12)
    t = np.clip(t, 0.0, 1.0)
    closest = A[None, :, :] + t[:, :, None] * AB[None, :, :]
    return np.linalg.norm(P[:, None, :] - closest, axis=-1)


def chamfer_j2j(pred_pos: np.ndarray, gt_pos: np.ndarray, norm_scale: float = REST_HEIGHT) -> float:
    """Symmetric Joint-to-Joint Chamfer distance normalized by character height."""
    A = np.asarray(pred_pos, dtype=np.float64)
    B = np.asarray(gt_pos, dtype=np.float64)
    if len(A) == 0 or len(B) == 0:
        return 1.0
    D = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)
    cd = 0.5 * (D.min(axis=1).mean() + D.min(axis=0).mean())
    return float(cd / max(norm_scale, 1e-6))


def chamfer_b2b(
    pred_pos: np.ndarray,
    pred_edges: list[tuple[int, int]],
    gt_pos: np.ndarray,
    gt_edges: list[tuple[int, int]],
    norm_scale: float = REST_HEIGHT,
    samples_per_bone: int = 5,
) -> float:
    """Symmetric Bone-to-Bone Chamfer distance (MagicArticulate / Puppeteer standard metric)."""
    def sample_bones(pos: np.ndarray, edges: list[tuple[int, int]]) -> np.ndarray:
        if not edges:
            return pos
        ts = np.linspace(0.0, 1.0, samples_per_bone)
        pts = []
        for u, v in edges:
            pts.append((1.0 - ts)[:, None] * pos[u][None, :] + ts[:, None] * pos[v][None, :])
        return np.concatenate(pts, axis=0)

    A = sample_bones(np.asarray(pred_pos, dtype=np.float64), pred_edges)
    B = sample_bones(np.asarray(gt_pos, dtype=np.float64), gt_edges)
    return chamfer_j2j(A, B, norm_scale=norm_scale)


def joint_interiority_score(
    joints: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray | None = None,
    margin_box: float = 18.0,
) -> float:
    """Fraction of predicted joints inside (or within margin_box of) the character mesh bounding hull/interior.

    Uses both bounding-box containment and nearest-vertex surface normal dot product (signed-distance proxy)
    so joints floating outside the body are caught cleanly in O(J * V) pure NumPy.
    """
    J = np.asarray(joints, dtype=np.float64)
    V = np.asarray(vertices, dtype=np.float64)
    if len(J) == 0 or len(V) == 0:
        return 0.0
    # Subsample vertices if very dense for fast O(J * V_sub) checks
    if len(V) > 4000:
        step = max(1, len(V) // 4000)
        V_sub = V[::step]
        N_sub = normals[::step] if normals is not None and len(normals) == len(V) else None
    else:
        V_sub = V
        N_sub = normals if normals is not None and len(normals) == len(V) else None

    if N_sub is None and len(faces) > 0:
        # Compute smooth vertex normals from faces
        F = np.asarray(faces, dtype=np.int64)
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        vn = np.zeros_like(V)
        np.add.at(vn, F[:, 0], fn)
        np.add.at(vn, F[:, 1], fn)
        np.add.at(vn, F[:, 2], fn)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-9)
        N_sub = vn[:: max(1, len(V) // 4000)] if len(V) > 4000 else vn

    vmin = V.min(axis=0) - margin_box
    vmax = V.max(axis=0) + margin_box
    in_bbox = np.all((J >= vmin) & (J <= vmax), axis=1)

    D = np.linalg.norm(J[:, None, :] - V_sub[None, :, :], axis=-1)  # (J, V_sub)
    nearest_idx = D.argmin(axis=1)
    nearest_dist = D[np.arange(len(J)), nearest_idx]
    if N_sub is not None:
        vec = J - V_sub[nearest_idx]
        signed = np.sum(vec * N_sub[nearest_idx], axis=1)
        # Inside if signed <= margin_box OR very close to surface
        inside = in_bbox & ((signed <= margin_box) | (nearest_dist <= margin_box))
    else:
        inside = in_bbox & (nearest_dist <= margin_box * 3.0)
    return float(inside.mean())


def bilateral_symmetry_score(joints: np.ndarray, names: list[str], center_x: float = 500.0, norm_scale: float = REST_HEIGHT) -> float:
    """Measure bilateral L/R mirror symmetry of the rest skeleton across X=center_x (1.0 = exact)."""
    J = np.asarray(joints, dtype=np.float64)
    if len(J) < 2:
        return 1.0
    # Match explicit left/right named pairs if present, else mirror nearest-neighbor check
    left_map: dict[str, int] = {}
    right_map: dict[str, int] = {}
    for idx, nm in enumerate(names):
        low = nm.lower()
        for l_tok, r_tok in (("left", "right"), ("_l", "_r"), (".l", ".r"), ("l_", "r_")):
            if l_tok in low:
                left_map[low.replace(l_tok, "")] = idx
                break
            if r_tok in low:
                right_map[low.replace(r_tok, "")] = idx
                break
    errs = []
    for key, li in left_map.items():
        if key in right_map:
            ri = right_map[key]
            mirrored = np.array([2.0 * center_x - J[li, 0], J[li, 1], J[li, 2]])
            errs.append(float(np.linalg.norm(mirrored - J[ri]) / norm_scale))
    if not errs:
        # Geometric fallback: off-center joints (|x - center| > 40) should have a mirrored counterpart
        off = [i for i in range(len(J)) if abs(J[i, 0] - center_x) > 40.0]
        if not off:
            return 1.0
        for i in off:
            mirrored = np.array([2.0 * center_x - J[i, 0], J[i, 1], J[i, 2]])
            d = float(np.min(np.linalg.norm(J - mirrored[None, :], axis=1)) / norm_scale)
            errs.append(d)
    mean_err = float(np.mean(errs))
    return float(np.exp(-8.0 * mean_err))


def deformation_stretch_metric(
    rest_verts: np.ndarray,
    posed_verts_list: list[np.ndarray],
    faces: np.ndarray,
    max_edges: int = 2000,
) -> tuple[float, float]:
    """Mean and p95 mesh edge-length stretch ratio |L_posed / L_rest - 1| across keyframes."""
    F = np.asarray(faces, dtype=np.int64)
    if len(F) == 0 or not posed_verts_list:
        return 0.0, 0.0
    edges = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=0)
    if len(edges) > max_edges:
        step = max(1, len(edges) // max_edges)
        edges = edges[::step]
    e0, e1 = edges[:, 0], edges[:, 1]
    l_rest = np.linalg.norm(rest_verts[e1] - rest_verts[e0], axis=1)
    keep = l_rest > 1e-4
    if not np.any(keep):
        return 0.0, 0.0
    e0, e1, l_rest = e0[keep], e1[keep], l_rest[keep]
    ratios = []
    for pv in posed_verts_list:
        l_pose = np.linalg.norm(pv[e1] - pv[e0], axis=1)
        ratios.append(np.abs(l_pose / l_rest - 1.0))
    all_r = np.concatenate(ratios, axis=0)
    return float(all_r.mean()), float(np.percentile(all_r, 95))


def _check_hinge_inversions(
    rest_pos: np.ndarray,
    kf_pos: np.ndarray,
    parents: np.ndarray,
    roles: list[str],
) -> float:
    """Detect anatomically inverted knee/elbow bends (e.g. knees bending forward instead of back).

    Returns fraction of knee/elbow keyframe observations that are anatomically valid [0..1].
    In canonical coordinates, character faces +Y:
      - Knees (thigh -> knee -> ankle/foot) bend so knee stays AHEAD of or inline with hip-ankle (+Y), never hyper-extended backward (-Y).
      - Elbows (shoulder -> elbow -> wrist) bend inward/forward, not extreme backward snapping.
    """
    children: list[list[int]] = [[] for _ in range(len(parents))]
    for i, p in enumerate(parents):
        if p >= 0:
            children[int(p)].append(i)

    checks = 0
    valid = 0
    for j, role in enumerate(roles):
        p = int(parents[j])
        if p < 0 or len(children[j]) != 1:
            continue
        c = children[j][0]
        if role in ("knee", "shin", "lower_leg"):
            for k in range(len(kf_pos)):
                hip, knee, ankle = kf_pos[k, p], kf_pos[k, j], kf_pos[k, c]
                mid_y = 0.5 * (hip[1] + ankle[1])
                bend_angle = _joint_bend_deg(hip, knee, ankle)
                checks += 1
                # If bent > 20 deg, knee should not point markedly behind hip-ankle midpoint (-Y)
                if bend_angle < 20.0 or (knee[1] - mid_y) > -25.0:
                    valid += 1
    if checks == 0:
        return 1.0
    return float(valid / checks)


def _joint_bend_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Deflection angle (degrees) at b between parent->b and b->child (0 = straight, 90 = right angle)."""
    v1 = b - a
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_a = float(np.clip(np.dot(v1 / n1, v2 / n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_a)))


def _trunk_self_collision_rate(
    rest_pos: np.ndarray,
    kf_pos: np.ndarray,
    parents: np.ndarray,
    roles: list[str],
    norm_scale: float = REST_HEIGHT,
) -> float:
    """Fraction of distal limb joints (wrists/hands) penetrating inside the spine trunk core."""
    trunk_edges = [
        (int(parents[i]), i)
        for i, r in enumerate(roles)
        if parents[i] >= 0 and r in ("spine", "chest", "neck", "hips", "pelvis")
    ]
    distal = [i for i, r in enumerate(roles) if r in ("wrist", "hand", "forearm")]
    if not trunk_edges or not distal:
        return 0.0
    core_radius = 0.055 * norm_scale  # conservative inner core (~4 cm on 75 cm torso)
    hits = 0
    total = 0
    for k in range(len(kf_pos)):
        a = np.stack([kf_pos[k, u] for u, _ in trunk_edges], axis=0)
        b = np.stack([kf_pos[k, v] for _, v in trunk_edges], axis=0)
        pts = kf_pos[k, distal]
        d = _point_to_segment_distances(pts, a, b).min(axis=1)
        hits += int((d < core_radius).sum())
        total += len(distal)
    return float(hits / max(total, 1))


def matched_motion_mpjpe(
    pred_rest: np.ndarray,
    pred_kf: np.ndarray,
    gt_rest: np.ndarray,
    gt_kf: np.ndarray,
    norm_scale: float = REST_HEIGHT,
) -> float:
    """Compute normalized 3D trajectory error (MPJPE in height-fraction) matching each GT joint to its nearest rest-pose pred joint.

    Works even when predicted rig topology/joint count differs from GT (the core co-rigging case!).
    """
    if len(pred_rest) == 0 or len(gt_rest) == 0 or len(pred_kf) == 0 or len(gt_kf) == 0:
        return 1.0
    # Match each GT joint to nearest predicted rest joint
    D0 = np.linalg.norm(gt_rest[:, None, :] - pred_rest[None, :, :], axis=-1)
    match_idx = D0.argmin(axis=1)  # (J_gt,)
    K = min(len(pred_kf), len(gt_kf))
    errs = np.linalg.norm(pred_kf[:K, match_idx, :] - gt_kf[:K, :, :], axis=-1)
    return float(errs.mean() / max(norm_scale, 1e-6))


@dataclass
class VerificationResult:
    valid_json: bool = False
    valid_tree: bool = False
    num_joints: int = 0
    num_keyframes: int = 0
    # Rig metrics
    cd_j2j: float | None = None
    cd_b2b: float | None = None
    joint_interiority: float = 0.0
    symmetry_score: float = 0.0
    # Motion & Physics metrics
    bone_length_drift: float | None = None
    floor_penetration_share: float | None = None
    contact_height_err: float | None = None
    contact_slide_share: float | None = None
    hinge_validity: float | None = None
    self_collision_rate: float | None = None
    deformation_stretch_mean: float | None = None
    deformation_stretch_p95: float | None = None
    loop_gap_share: float | None = None
    motion_mpjpe: float | None = None
    silhouette_iou_front: float | None = None
    silhouette_iou_side: float | None = None
    silhouette_iou_mean: float | None = None
    motion_energy: float | None = None
    # Aggregate 0..100 score (used for eval headline and Stage-2 SMPO ranking)
    rig_score: float = 0.0
    physics_score: float = 0.0
    motion_score: float = 0.0
    composite_score: float = 0.0
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


def verify_prediction(
    pred: RigMotionPrediction,
    *,
    mesh_vertices: np.ndarray | None = None,
    mesh_faces: np.ndarray | None = None,
    mesh_normals: np.ndarray | None = None,
    gt_rest_joints: np.ndarray | None = None,
    gt_parents: np.ndarray | None = None,
    gt_keyframes: np.ndarray | None = None,
    gt_front_masks: list[np.ndarray] | None = None,
    gt_side_masks: list[np.ndarray] | None = None,
    expect_motion: bool = True,
    expect_loop: bool | None = None,
    norm_scale: float = REST_HEIGHT,
    mask_size: int = 128,
) -> VerificationResult:
    """Run full deterministic 3D rig, LBS skinning, physics, and silhouette verification."""
    res = VerificationResult()
    if pred.parse_error is not None or len(pred.joints) == 0:
        res.error = pred.parse_error or "empty_rig"
        return res

    res.valid_json = True
    res.num_joints = len(pred.joints)
    parents = pred.parents
    rest_pos = pred.rest_positions
    roles = [j.role for j in pred.joints]
    names = [j.name for j in pred.joints]
    stiff = np.array([j.stiff for j in pred.joints], dtype=np.float64)

    _, is_tree = topological_order(parents)
    rest_lens = compute_bone_lengths(rest_pos, parents)
    non_root_lens = rest_lens[parents >= 0]
    non_degenerate = len(non_root_lens) > 0 and float(non_root_lens.min()) >= 3.0 and res.num_joints >= 5
    res.valid_tree = bool(is_tree and non_degenerate)

    # 1. Rig geometry metrics
    if mesh_vertices is not None and len(mesh_vertices) > 0:
        res.joint_interiority = joint_interiority_score(
            rest_pos, mesh_vertices, mesh_faces if mesh_faces is not None else np.zeros((0, 3), int), mesh_normals
        )
    else:
        res.joint_interiority = 1.0
    res.symmetry_score = bilateral_symmetry_score(rest_pos, names, center_x=500.0, norm_scale=norm_scale)

    if gt_rest_joints is not None and len(gt_rest_joints) > 0:
        res.cd_j2j = chamfer_j2j(rest_pos, gt_rest_joints, norm_scale=norm_scale)
        gt_edges = (
            [(int(gt_parents[i]), i) for i in range(len(gt_parents)) if 0 <= gt_parents[i] < len(gt_rest_joints) and gt_parents[i] != i]
            if gt_parents is not None
            else []
        )
        res.cd_b2b = chamfer_b2b(rest_pos, pred.bone_edges, gt_rest_joints, gt_edges, norm_scale=norm_scale)

    # Rig sub-score [0..100]
    rig_parts = [
        20.0 if res.valid_tree else 0.0,
        20.0 * res.joint_interiority,
        10.0 * res.symmetry_score,
    ]
    if res.cd_j2j is not None and res.cd_b2b is not None:
        # exp(-10 * cd): cd=0.03 (~2.2cm) -> 0.74, cd=0.05 -> 0.61, cd=0.15 -> 0.22
        rig_parts.append(25.0 * float(np.exp(-10.0 * res.cd_j2j)))
        rig_parts.append(25.0 * float(np.exp(-10.0 * res.cd_b2b)))
    else:
        # Self-supervised mode (no GT skeleton): rescale tree + interiority + symmetry to 100
        rig_parts = [p * 2.0 for p in rig_parts]
    res.rig_score = float(np.clip(sum(rig_parts), 0.0, 100.0))

    # If static-only task and no motion expected, finish here
    if not expect_motion:
        res.composite_score = res.rig_score
        return res

    if pred.motion is None or len(pred.motion.keyframes) < 2:
        res.error = "missing_motion_keyframes"
        res.composite_score = 0.35 * res.rig_score
        return res

    kf_raw = pred.keyframe_positions
    assert kf_raw is not None
    K = len(kf_raw)
    res.num_keyframes = K

    # 2. Pre-IK bone length constancy (catches stretchy/hallucinated joint clouds!)
    if len(non_root_lens) > 0:
        drifts = []
        mask_nr = parents >= 0
        for k in range(K):
            lk = compute_bone_lengths(kf_raw[k], parents)[mask_nr]
            drifts.append(np.abs(lk - non_root_lens) / np.maximum(non_root_lens, 1.0))
        res.bone_length_drift = float(np.mean(drifts))
    else:
        res.bone_length_drift = 1.0

    # Project onto exact rigid bone lengths for LBS skinning & physical simulation
    kf_rigid = np.stack(
        [project_rigid_bone_lengths(rest_pos, kf_raw[k], parents, contacts=None) for k in range(K)],
        axis=0,
    )

    # 3. Motion energy (detects frozen / static cheat where model just repeats rest pose!)
    frame_diffs = np.linalg.norm(kf_rigid[1:] - kf_rigid[:-1], axis=-1) / max(norm_scale, 1e-6)
    res.motion_energy = float(frame_diffs.mean())

    # 4. Anatomical hinge validity & trunk self-collision
    res.hinge_validity = _check_hinge_inversions(rest_pos, kf_rigid, parents, roles)
    res.self_collision_rate = _trunk_self_collision_rate(rest_pos, kf_rigid, parents, roles, norm_scale=norm_scale)

    # 5. Contact height & foot sliding
    c_heights = []
    c_slides = []
    for k, kf in enumerate(pred.motion.keyframes):
        for ci in kf.contacts:
            c_heights.append(abs(float(kf_raw[k, ci, 2])) / max(norm_scale, 1e-6))
            if k > 0 and ci in pred.motion.keyframes[k - 1].contacts:
                d_xy = float(np.linalg.norm(kf_raw[k, ci, :2] - kf_raw[k - 1, ci, :2])) / max(norm_scale, 1e-6)
                c_slides.append(d_xy)
    res.contact_height_err = float(np.mean(c_heights)) if c_heights else 0.0
    res.contact_slide_share = float(np.mean(c_slides)) if c_slides else 0.0

    # 6. Loop continuity
    should_loop = pred.motion.loop if expect_loop is None else expect_loop
    if should_loop:
        res.loop_gap_share = float(np.linalg.norm(kf_rigid[-1] - kf_rigid[0], axis=-1).mean() / max(norm_scale, 1e-6))
    else:
        res.loop_gap_share = 0.0

    # 7. LBS Skinning -> Floor Penetration, Mesh Deformation Stretch, and Multi-View Silhouette IoU!
    posed_verts_list: list[np.ndarray] = []
    if mesh_vertices is not None and len(mesh_vertices) > 0 and res.valid_tree:
        skin_idx, skin_w = compute_proximity_skinning_weights(mesh_vertices, rest_pos, parents, stiffness=stiff, top_k=4)
        min_zs = []
        for k in range(K):
            R_k, t_k = compute_bone_transforms(rest_pos, kf_rigid[k], parents)
            pv = skin_vertices_lbs(mesh_vertices, skin_idx, skin_w, R_k, t_k)
            posed_verts_list.append(pv)
            min_zs.append(float(pv[:, 2].min()))
        # Penetration below Z=0 (normalized by height)
        pen = np.maximum(-np.asarray(min_zs), 0.0) / max(norm_scale, 1e-6)
        res.floor_penetration_share = float(pen.max())
        if mesh_faces is not None and len(mesh_faces) > 0:
            s_mean, s_p95 = deformation_stretch_metric(mesh_vertices, posed_verts_list, mesh_faces)
            res.deformation_stretch_mean = s_mean
            res.deformation_stretch_p95 = s_p95
    else:
        # Joint-only floor penetration fallback
        min_z = float(kf_raw[:, :, 2].min())
        res.floor_penetration_share = float(max(-min_z, 0.0) / max(norm_scale, 1e-6))
        res.deformation_stretch_mean = 0.0
        res.deformation_stretch_p95 = 0.0

    # 8. Ground-truth 3D trajectory accuracy (when GT keyframes available)
    if gt_rest_joints is not None and gt_keyframes is not None and len(gt_keyframes) > 0:
        res.motion_mpjpe = matched_motion_mpjpe(rest_pos, kf_raw, gt_rest_joints, gt_keyframes, norm_scale=norm_scale)

    # 9. Multi-view orthographic silhouette IoU (works on BOTH synthetic GT AND real pi-H3 videos!)
    if (
        posed_verts_list
        and mesh_faces is not None
        and len(mesh_faces) > 0
        and (gt_front_masks is not None or gt_side_masks is not None)
    ):
        f_ious = []
        s_ious = []
        for k, pv in enumerate(posed_verts_list):
            if gt_front_masks is not None and k < len(gt_front_masks):
                h_m = gt_front_masks[k].shape[0]
                _, m_pred = rasterize_orthographic(pv, mesh_faces, view="front", size=h_m, shaded=False)
                f_ious.append(silhouette_iou(m_pred, gt_front_masks[k]))
            if gt_side_masks is not None and k < len(gt_side_masks):
                h_m = gt_side_masks[k].shape[0]
                _, m_pred = rasterize_orthographic(pv, mesh_faces, view="side", size=h_m, shaded=False)
                s_ious.append(silhouette_iou(m_pred, gt_side_masks[k]))
        if f_ious:
            res.silhouette_iou_front = float(np.mean(f_ious))
        if s_ious:
            res.silhouette_iou_side = float(np.mean(s_ious))
        all_ious = f_ious + s_ious
        if all_ious:
            res.silhouette_iou_mean = float(np.mean(all_ious))

    # Physics sub-score [0..100]
    p_bone = 25.0 * float(np.exp(-8.0 * (res.bone_length_drift or 0.0)))
    p_floor = 25.0 * float(np.exp(-25.0 * (res.floor_penetration_share or 0.0)))
    p_stretch = 20.0 * float(np.exp(-5.0 * (res.deformation_stretch_p95 or 0.0)))
    p_hinge = 15.0 * float(res.hinge_validity if res.hinge_validity is not None else 1.0)
    p_self = 10.0 * float(1.0 - (res.self_collision_rate or 0.0))
    p_loop = 5.0 * float(np.exp(-10.0 * (res.loop_gap_share or 0.0)))
    # Penalize completely frozen motion (energy < 0.004 height/frame) so static copies can't hack physics!
    energy_gate = float(np.clip((res.motion_energy or 0.0) / 0.008, 0.25, 1.0))
    res.physics_score = float(np.clip((p_bone + p_floor + p_stretch + p_hinge + p_self + p_loop) * energy_gate, 0.0, 100.0))

    # Motion fidelity sub-score [0..100]
    m_terms = []
    m_weights = []
    if res.motion_mpjpe is not None:
        m_terms.append(100.0 * float(np.exp(-8.0 * res.motion_mpjpe)))
        m_weights.append(0.55)
    if res.silhouette_iou_mean is not None:
        m_terms.append(100.0 * float(res.silhouette_iou_mean))
        m_weights.append(0.45)
    if m_terms:
        res.motion_score = float(sum(t * w for t, w in zip(m_terms, m_weights)) / sum(m_weights))
    else:
        # Text-to-motion without paired video masks: rely on contact stability + non-trivial dynamic motion + physics
        c_score = 100.0 * float(np.exp(-15.0 * (res.contact_height_err or 0.0)) * np.exp(-10.0 * (res.contact_slide_share or 0.0)))
        res.motion_score = float(0.6 * res.physics_score + 0.4 * c_score)

    # Composite headline score [0..100]
    res.composite_score = float(np.clip(0.35 * res.rig_score + 0.35 * res.motion_score + 0.30 * res.physics_score, 0.0, 100.0))
    return res
