"""Zero-dependency pure-NumPy glTF 2.0 (.glb) skinned animation exporter for MotionRig predictions.

Converts a canonical MotionRig [0..1000]^3 Z-up mesh + predicted skeleton & 6-keyframe motion into a
standard Y-up metric glTF 2.0 binary (.glb) with:
  - Smooth vertex normals & neutral clay PBR material
  - Top-4 stiffness-modulated LBS skinning weights (JOINTS_0, WEIGHTS_0) & exact inverseBindMatrices
  - Hierarchical skeleton nodes with rigid-bone IK projection
  - 24 fps Catmull-Rom upsampled local joint translation & quaternion rotation animation channels

Loadable directly in Apple RealityKit / SwiftUI Metal Review App, Three.js, and Blender.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from projects.motionrig.kinematics import (
    compute_bone_transforms,
    compute_proximity_skinning_weights,
    interpolate_keyframes_catmull_rom,
    project_rigid_bone_lengths,
    topological_order,
)
from projects.motionrig.schema import REST_HEIGHT, RigMotionPrediction

if TYPE_CHECKING:
    from projects.motionrig.video_fit import Animation


def _box_zup_to_gltf_yup(pts: np.ndarray, target_height_m: float = 1.7) -> np.ndarray:
    """Convert MotionRig canonical Z-up [0..1000]^3 -> glTF Y-up metric (X right, Y up, Z forward)."""
    scale = target_height_m / REST_HEIGHT
    p = np.asarray(pts, dtype=np.float64)
    out = np.empty_like(p)
    out[..., 0] = (p[..., 0] - 500.0) * scale   # X -> X
    out[..., 1] = p[..., 2] * scale             # Z -> Y (up, floor at Y=0)
    out[..., 2] = (p[..., 1] - 500.0) * scale   # Y -> Z (forward)
    return out


def _rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 proper rotation matrix -> unit quaternion [x, y, z, w] (glTF convention)."""
    m = np.asarray(R, dtype=np.float64)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 1e-12)) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], 1e-12)) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], 1e-12)) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    n = float(np.linalg.norm(q))
    return (q / max(n, 1e-12)).astype(np.float32)


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray, *, shared: bool = False) -> np.ndarray:
    if shared:
        # Accumulate area on the geometric surface, then restore the texture splits.
        positions, inverse = np.unique(verts, axis=0, return_inverse=True)
        inverse = inverse.ravel()
        return _compute_vertex_normals(positions, inverse[faces])[inverse]
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    return (vn / np.maximum(norms, 1e-8)).astype(np.float32)


def export_prediction_to_glb(
    vertices_box: np.ndarray,
    faces: np.ndarray,
    pred: RigMotionPrediction,
    out_path: str | Path,
    *,
    fps: int = 24,
    target_height_m: float = 1.7,
    clip_name: str = "MotionRig",
    apply_rigid_ik: bool = True,
    skin: tuple[np.ndarray, np.ndarray] | None = None,
    animation: Animation | None = None,
    link_offsets: np.ndarray | None = None,
    times_s: np.ndarray | None = None,
    smooth_seams: bool = False,
) -> Path:
    """Export a skinned glTF. Link offsets are parent-space deltas in box units.

    An explicit playback clock overrides the prediction's sparse timing.
    Preserve event durations even when a solver inserted intermediate keys.
    """
    if not pred.joints:
        raise ValueError("Prediction has no rig joints to export")

    verts_box = np.asarray(vertices_box, dtype=np.float64)
    faces_arr = np.asarray(faces, dtype=np.uint32)
    rest_box = pred.rest_positions
    if times_s is not None:
        times_s = np.asarray(times_s, dtype=np.float32)
        if (
            animation is None or times_s.ndim != 1 or len(times_s) < 2 or times_s[0] != 0
            or not np.isfinite(times_s).all() or not np.all(np.diff(times_s) > 0)
        ):
            raise ValueError("An explicit animation clock needs increasing float32 seconds from zero")
    if animation is not None:
        if skin is not None or (times_s is None and (pred.motion is None or not pred.motion.keyframes)):
            raise ValueError("An animation supplies its own skin and requires motion timing")
        rest_box = animation.pivots
        skin = animation.indices, animation.weights
    parents = pred.parents
    J = len(pred.joints)
    if link_offsets is not None:
        if (
            animation is None or link_offsets.shape != (len(animation.roots), J, 3)
            or not np.isfinite(link_offsets).all() or np.any(link_offsets[:, parents < 0] != 0)
        ):
            raise ValueError("Expected synchronized non-root offsets and an explicit animation")
        # Translation channels avoid multiplying scales into the descendants.
        link_offsets = link_offsets[:, :, [0, 2, 1]] * (target_height_m / REST_HEIGHT)
    order, is_tree = topological_order(parents)
    if not is_tree:
        # Fallback to flat hierarchy rooted at 0 so GLB remains valid for inspection
        parents = np.array([-1] + [0] * (J - 1), dtype=np.int64)
        order = list(range(J))

    if skin is None:
        stiff = np.array([j.stiff for j in pred.joints], dtype=np.float64)
        skin_idx, skin_w = compute_proximity_skinning_weights(
            verts_box, rest_box, parents, stiffness=stiff, top_k=4,
        )
    else:
        skin_idx, skin_w = skin
        if (
            not is_tree
            or skin_idx.shape != skin_w.shape
            or skin_idx.ndim != 2
            or skin_idx.shape[0] != len(verts_box)
            or not 1 <= skin_idx.shape[1] <= 4
            or not np.issubdtype(skin_idx.dtype, np.integer)
            or np.any(skin_idx < 0)
            or np.any(skin_idx >= J)
            or np.any(skin_w < 0)
            or not np.allclose(skin_w.sum(axis=1), 1.0)
        ):
            raise ValueError("Explicit skin must contain one to four normalized influences per vertex")
    K = skin_idx.shape[1]
    joints_u16 = np.zeros((len(verts_box), 4), dtype=np.uint16)
    weights_f32 = np.zeros((len(verts_box), 4), dtype=np.float32)
    joints_u16[:, :K] = skin_idx.astype(np.uint16)
    weights_f32[:, :K] = skin_w.astype(np.float32)
    weights_f32 /= np.maximum(weights_f32.sum(axis=1, keepdims=True), 1e-8)

    # Sparse projection can leave an inactive slot pointing to a real joint.
    joints_u16[weights_f32 == 0] = 0

    # Convert rest mesh & joints to glTF Y-up metric coordinates
    verts_gl = _box_zup_to_gltf_yup(verts_box, target_height_m).astype(np.float32)
    normals_gl = _compute_vertex_normals(
        verts_gl.astype(np.float64), faces_arr.astype(np.int64), shared=smooth_seams
    )
    rest_gl = _box_zup_to_gltf_yup(rest_box, target_height_m)

    # Change-of-basis matrix P mapping Z-up box vectors -> Y-up glTF vectors: (x, y, z) -> (x, z, y)
    # Note det(P) = -1, so for proper rotations we compute bone transforms directly in Y-up metric space!
    # Inverse bind matrices: at rest, each joint world transform is pure translation T(rest_gl[j]), so IBM = T(-rest_gl[j]).
    ibms = np.zeros((J, 4, 4), dtype=np.float32)
    for j in range(J):
        m = np.eye(4, dtype=np.float32)
        m[:3, 3] = -rest_gl[j].astype(np.float32)
        # glTF stores 4x4 matrices in column-major order -> transpose when flattening row-major C arrays!
        ibms[j] = m.T

    # Build binary buffer + accessors cleanly
    buf = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []

    def add_accessor(
        arr: np.ndarray,
        component_type: int,
        acc_type: str,
        target: int | None = None,
        include_minmax: bool = False,
    ) -> int:
        raw = np.ascontiguousarray(arr).tobytes()
        while len(buf) % 4 != 0:
            buf.append(0)
        offset = len(buf)
        buf.extend(raw)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        bv_idx = len(buffer_views)
        buffer_views.append(bv)
        acc: dict[str, Any] = {
            "bufferView": bv_idx,
            "componentType": component_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if include_minmax and arr.size > 0:
            if arr.ndim == 1:
                acc["min"] = [float(arr.min())]
                acc["max"] = [float(arr.max())]
            else:
                acc["min"] = [float(x) for x in arr.min(axis=0)]
                acc["max"] = [float(x) for x in arr.max(axis=0)]
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    pos_acc = add_accessor(verts_gl, 5126, "VEC3", target=34962, include_minmax=True)
    nrm_acc = add_accessor(normals_gl, 5126, "VEC3", target=34962)
    jnt_acc = add_accessor(joints_u16, 5123, "VEC4", target=34962)
    wgt_acc = add_accessor(weights_f32, 5126, "VEC4", target=34962)
    idx_acc = add_accessor(faces_arr.reshape(-1), 5125, "SCALAR", target=34963)
    ibm_acc = add_accessor(ibms.reshape(J, 16), 5126, "MAT4")

    # Nodes: node 0..J-1 are skeleton joints, node J is the skinned mesh node
    children: list[list[int]] = [[] for _ in range(J)]
    root_idx = 0
    for j in range(J):
        p = int(parents[j])
        if p >= 0:
            children[p].append(j)
        else:
            root_idx = j

    nodes: list[dict[str, Any]] = []
    for j in range(J):
        p = int(parents[j])
        local_t = rest_gl[j] - rest_gl[p] if p >= 0 else rest_gl[j]
        nd: dict[str, Any] = {
            "name": pred.joints[j].name or f"joint_{j}",
            "translation": [float(x) for x in local_t],
            "rotation": [0.0, 0.0, 0.0, 1.0],
        }
        if children[j]:
            nd["children"] = children[j]
        nodes.append(nd)

    mesh_node_idx = J
    nodes.append({
        "name": "CharacterMesh",
        "mesh": 0,
        "skin": 0,
    })

    # Animation channels (if motion present)
    animations: list[dict[str, Any]] = []
    if times_s is not None or (pred.motion is not None and pred.motion.keyframes):
        if times_s is None:
            kfs = pred.motion.keyframes
            kf_t = np.array([kf.t for kf in kfs], dtype=np.float64)
            duration = max(0.25, float(pred.motion.duration_s))
            if animation is not None:
                if len(kf_t) < 2 or not np.all(np.diff(kf_t) > 0):
                    raise ValueError("Expected strictly increasing keyframe times")
                times_s = ((kf_t - kf_t[0]) * duration / (kf_t[-1] - kf_t[0])).astype(np.float32)
        if animation is not None:
            times = times_s
            if animation.rotations.shape != (len(times), J, 3, 3) or animation.roots.shape != (len(times), 3):
                raise ValueError("Expected one rotation per joint and root position per keyframe")
            dense_box = animation.roots
        else:
            kf_pos = np.stack([kf.pos for kf in kfs], axis=0)
            if apply_rigid_ik:
                kf_pos = np.stack([
                    project_rigid_bone_lengths(rest_box, kf_pos[k], parents, contacts=kfs[k].contacts)
                    for k in range(len(kfs))
                ])
            num_frames = max(12, int(round(duration * fps)))
            dense_box = interpolate_keyframes_catmull_rom(kf_pos, kf_t, num_frames=num_frames, loop=pred.motion.loop)
            if pred.motion.loop:
                dense_box = np.concatenate([dense_box, dense_box[:1]], axis=0)
            times = np.linspace(0.0, duration, len(dense_box), dtype=np.float32)
        F = len(dense_box)
        time_acc = add_accessor(times, 5126, "SCALAR", include_minmax=True)

        # Compute world rotation R_world[f, j] directly in glTF Y-up metric space, then extract local R & T!
        local_quats = np.zeros((F, J, 4), dtype=np.float32)
        local_trans = np.zeros((F, J, 3), dtype=np.float32)
        for f in range(F):
            posed_gl = _box_zup_to_gltf_yup(dense_box[f], target_height_m)
            if animation is None:
                R_world, _ = compute_bone_transforms(rest_gl, posed_gl, parents)
            else:
                R_world = animation.rotations[f][:, [0, 2, 1]][:, :, [0, 2, 1]]
            for j in order:
                p = int(parents[j])
                if p < 0:
                    R_loc = R_world[j]
                    t_loc = posed_gl[j] if animation is None else posed_gl
                else:
                    R_loc = R_world[p].T @ R_world[j]
                    t_loc = rest_gl[j] - rest_gl[p]
                    if animation is None:
                        t_loc = R_world[p].T @ (posed_gl[j] - posed_gl[p])
                    elif link_offsets is not None:
                        t_loc = t_loc + link_offsets[f, j]
                q = _rotmat_to_quat_xyzw(R_loc)
                # Ensure quaternion hemisphere continuity across frames
                if f > 0 and float(np.dot(q, local_quats[f - 1, j])) < 0.0:
                    q = -q
                local_quats[f, j] = q
                local_trans[f, j] = t_loc.astype(np.float32)

        samplers: list[dict[str, Any]] = []
        channels: list[dict[str, Any]] = []
        for j in range(J):
            q_acc = add_accessor(local_quats[:, j, :], 5126, "VEC4")
            s_q = len(samplers)
            samplers.append({"input": time_acc, "interpolation": "LINEAR", "output": q_acc})
            channels.append({"sampler": s_q, "target": {"node": j, "path": "rotation"}})

            # Animate root translation (and any joint with noticeable local translation)
            moved = link_offsets is not None and np.any(link_offsets[:, j] != 0)
            if j == root_idx or moved or (animation is None and not apply_rigid_ik):
                t_acc = add_accessor(local_trans[:, j, :], 5126, "VEC3")
                s_t = len(samplers)
                samplers.append({"input": time_acc, "interpolation": "LINEAR", "output": t_acc})
                channels.append({"sampler": s_t, "target": {"node": j, "path": "translation"}})

        animations.append({"name": clip_name, "channels": channels, "samplers": samplers})

    while len(buf) % 4 != 0:
        buf.append(0)

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "MotionRig glTF Exporter"},
        "scene": 0,
        "scenes": [{"name": "Scene", "nodes": [root_idx, mesh_node_idx]}],
        "nodes": nodes,
        "materials": [{
            "name": "MotionRigClay",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.76, 0.78, 0.84, 1.0],
                "metallicFactor": 0.05,
                "roughnessFactor": 0.65,
            },
        }],
        "meshes": [{
            "name": "Character",
            "primitives": [{
                "attributes": {
                    "POSITION": pos_acc,
                    "NORMAL": nrm_acc,
                    "JOINTS_0": jnt_acc,
                    "WEIGHTS_0": wgt_acc,
                },
                "indices": idx_acc,
                "material": 0,
            }],
        }],
        "skins": [{
            "name": "MotionRigSkeleton",
            "inverseBindMatrices": ibm_acc,
            "joints": list(range(J)),
            "skeleton": root_idx,
        }],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(buf)}],
    }
    if animations:
        gltf["animations"] = animations

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(buf)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    json_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    bin_chunk = struct.pack("<II", len(buf), 0x004E4942) + bytes(buf)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(header + json_chunk + bin_chunk)
    return out_p
