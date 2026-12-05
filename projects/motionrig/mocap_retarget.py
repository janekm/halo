"""Pure-NumPy glTF skeleton animation reader, Mixamo/Articulation-XL2.0 skeleton pruner & retargeter,
and multi-topology procedural creature animator.

Supports:
  1. Reading uncompressed skeleton/*.glb animations from codepawl/{100style,cmu-mocap,parkour,rocketbox}-glb.
  2. Pruning dense finger/face bones in Articulation-XL2.0 into crisp 14..28-bone rigs while folding
     sparse LBS skinning weights cleanly onto surviving ancestor bones.
  3. Proportion-preserving direction-based 3D retargeting from mocap skeletons onto arbitrary biped rigs
     in Articulation-XL2.0 (preserving exact bone lengths, floor grounding Z=0, and foot contacts).
  4. Procedural multi-topology motions for quadrupeds, winged creatures, tailed characters, and mascots.
  5. AI-video visual degradations (from video2rig-mac) on rendered filmstrips for sim-to-pi-H3 transfer.
"""
from __future__ import annotations

import re
import struct
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from .kinematics import (
    compute_bone_lengths,
    compute_bone_transforms,
    project_rigid_bone_lengths,
    rotation_between_vectors,
    skin_vertices_sparse_csr,
    topological_order,
)
from .schema import REST_HEIGHT, normalize_mesh_and_joints


# ---------------------------------------------------------------------------
# 1. Canonical joint role inference & Articulation-XL2.0 skeleton pruning
# ---------------------------------------------------------------------------

_FINGER_PAT = re.compile(
    r"(thumb|index|middle|ring|pinky|little|finger|metacarpal|phalanx|eye|eyelid|brow|lip|cheek|tongue|teeth|nose|hair_tip|end$|_end$)",
    re.IGNORECASE,
)

# Canonical 18 semantic slots for biped mocap retargeting
BIPED_SLOTS = (
    "hips", "spine", "chest", "neck", "head",
    "left_shoulder", "left_upper_arm", "left_forearm", "left_hand",
    "right_shoulder", "right_upper_arm", "right_forearm", "right_hand",
    "left_thigh", "left_knee", "left_foot", "left_toe",
    "right_thigh", "right_knee", "right_foot", "right_toe",
)

ROLE_LIMITS_DEG: dict[str, tuple[int, int, int]] = {
    "root": (180, 180, 180),
    "hips": (180, 180, 180),
    "spine": (35, 30, 25),
    "chest": (30, 30, 25),
    "neck": (35, 45, 30),
    "head": (45, 55, 35),
    "shoulder": (30, 20, 30),
    "clavicle": (30, 20, 30),
    "upper_arm": (130, 60, 120),
    "forearm": (135, 45, 25),
    "hand": (70, 35, 40),
    "thigh": (120, 45, 65),
    "knee": (135, 15, 10),
    "foot": (55, 25, 25),
    "toe": (45, 10, 10),
    "tail": (55, 35, 55),
    "ear": (45, 20, 45),
    "wing": (95, 35, 75),
    "jaw": (45, 5, 5),
    "cloth": (60, 30, 60),
    "limb": (90, 35, 60),
}

ROLE_STIFFNESS: dict[str, float] = {
    "root": 0.60, "hips": 0.60, "spine": 0.50, "chest": 0.65,
    "neck": 0.55, "head": 0.88, "shoulder": 0.45, "clavicle": 0.45,
    "upper_arm": 0.55, "forearm": 0.65, "hand": 0.78,
    "thigh": 0.55, "knee": 0.65, "foot": 0.82, "toe": 0.75,
    "tail": 0.40, "ear": 0.45, "wing": 0.60, "jaw": 0.80, "cloth": 0.30, "limb": 0.55,
}


def _side_prefix(name: str) -> str:
    low = name.lower()
    if any(t in low for t in ("left", "_l_", ".l", "_l", "l_", "lhip", "lfemur", "ltibia", "lfoot", "ltoe", "lclavicle", "lhumerus", "lradius", "lwrist", "lhand", "lt")):
        if not any(t in low for t in ("right", "_r_", ".r", "_r", "r_", "rhip", "rfemur", "rtibia", "rfoot", "rtoe", "rclavicle", "rhumerus", "rradius", "rwrist", "rhand", "rt")):
            return "left_"
    if any(t in low for t in ("right", "_r_", ".r", "_r", "r_", "rhip", "rfemur", "rtibia", "rfoot", "rtoe", "rclavicle", "rhumerus", "rradius", "rwrist", "rhand", "rt")):
        return "right_"
    return ""


def infer_joint_role_and_slot(name: str, is_root: bool = False) -> tuple[str, str | None]:
    """Map raw joint name (Mixamo, CMU, 100STYLE, Parkour, Rocketbox, generic) -> (role, canonical_biped_slot)."""
    low = name.lower().replace("mixamorig:", "").replace("mixamorig_", "")
    side = _side_prefix(low)

    if is_root or any(t in low for t in ("hips", "pelvis", "root")):
        if not side and "thigh" not in low and "leg" not in low:
            return ("root" if is_root else "hips"), "hips"
    if "tail" in low:
        return "tail", None
    if "wing" in low:
        return "wing", None
    if "ear" in low:
        return "ear", None
    if "jaw" in low:
        return "jaw", None
    if any(t in low for t in ("cape", "cloak", "scarf", "skirt", "cloth", "coat")):
        return "cloth", None

    # Head / Neck / Spine
    if "head" in low:
        return "head", "head"
    if "neck" in low:
        return "neck", "neck"
    if any(t in low for t in ("chest", "thorax", "upperback", "spine2", "spine_02", "spine_03", "torso")):
        return "chest", "chest"
    if any(t in low for t in ("spine", "lowerback", "waist", "abdomen")):
        return "spine", "spine"

    # Arms
    if any(t in low for t in ("clavicle", "collar", "shoulder")) and not any(t in low for t in ("upperarm", "upper_arm")):
        # Note: in 100STYLE "RightCollar" is clavicle and "RightShoulder" is upper_arm!
        if "collar" in low or "clavicle" in low:
            return "shoulder", f"{side}shoulder" if side else None
        # For Mixamo "LeftShoulder" is clavicle and "LeftArm" is upper_arm
        return "shoulder", f"{side}shoulder" if side else None
    if any(t in low for t in ("forearm", "lowerarm", "lower_arm", "elbow", "radius")):
        return "forearm", f"{side}forearm" if side else None
    if any(t in low for t in ("hand", "wrist")):
        return "hand", f"{side}hand" if side else None
    if any(t in low for t in ("upperarm", "upper_arm", "humerus", "arm")):
        return "upper_arm", f"{side}upper_arm" if side else None

    # Legs
    if any(t in low for t in ("toe", "ball")):
        return "toe", f"{side}toe" if side else None
    if any(t in low for t in ("foot", "ankle", "paw", "hoof")):
        return "foot", f"{side}foot" if side else None
    if any(t in low for t in ("shin", "calf", "knee", "tibia", "lowerleg", "lower_leg")) or (
        "leg" in low and not any(t in low for t in ("upleg", "upper", "thigh"))
    ):
        return "knee", f"{side}knee" if side else None
    if any(t in low for t in ("thigh", "upleg", "upperleg", "upper_leg", "femur", "hipjoint", "hip")):
        return "thigh", f"{side}thigh" if side else None

    return "limb", None


def build_parents_from_bones(num_joints: int, bones: np.ndarray, root_index: int) -> np.ndarray:
    """Convert Articulation-XL2.0 bones (B, 2) edges + root_index into a parent array (J,)."""
    adj: list[list[int]] = [[] for _ in range(num_joints)]
    for u, v in np.asarray(bones, dtype=np.int64):
        u_i, v_i = int(u), int(v)
        if 0 <= u_i < num_joints and 0 <= v_i < num_joints and u_i != v_i:
            adj[u_i].append(v_i)
            adj[v_i].append(u_i)
    parents = np.full(num_joints, -1, dtype=np.int64)
    visited = np.zeros(num_joints, dtype=bool)
    r = int(root_index) if 0 <= int(root_index) < num_joints else 0
    queue = [r]
    visited[r] = True
    while queue:
        cur = queue.pop(0)
        for nxt in adj[cur]:
            if not visited[nxt]:
                visited[nxt] = True
                parents[nxt] = cur
                queue.append(nxt)
    return parents


def prune_axl_skeleton(
    item: dict[str, Any],
    max_joints: int = 28,
) -> dict[str, Any] | None:
    """Normalize an Articulation-XL2.0 entry to [0..1000]^3 and prune fingers/face clutter cleanly.

    Skinning weights of pruned joints are folded into their nearest surviving ancestor joint
    so exact LBS mesh deformation remains seamless!
    """
    verts_raw = np.asarray(item["vertices"], dtype=np.float64)
    faces = np.asarray(item["faces"], dtype=np.int64)
    joints_raw = np.asarray(item["joints"], dtype=np.float64)
    bones_raw = np.asarray(item["bones"], dtype=np.int64)
    root_idx = int(item.get("root_index", 0))
    jnames_raw = [str(x) for x in item.get("joint_names", [f"joint_{i}" for i in range(len(joints_raw))])]

    J_orig = len(joints_raw)
    if J_orig < 6 or len(verts_raw) < 50 or len(faces) < 50:
        return None
    parents_orig = build_parents_from_bones(J_orig, bones_raw, root_idx)
    order_orig, ok = topological_order(parents_orig)
    if not ok:
        return None

    # Determine up-axis automatically (Articulation-XL2.0 is predominantly Y-up; some Z-up)
    sp = verts_raw.max(axis=0) - verts_raw.min(axis=0)
    up_axis = 1 if sp[1] >= sp[2] * 0.85 else 2
    forward_axis = 2 if up_axis == 1 else 1
    verts_box, joints_box, norm_meta = normalize_mesh_and_joints(
        verts_raw, joints_raw, up_axis=up_axis, forward_axis=forward_axis, forward_sign=1.0, rest_height=REST_HEIGHT
    )
    # Orient facing +Y: if head/nose or toes point predominantly -Y relative to ankles/hips, flip Y & X (180 deg Z)
    toe_ys, ankle_ys = [], []
    for i, nm in enumerate(jnames_raw):
        low = nm.lower()
        if "toe" in low:
            toe_ys.append(joints_box[i, 1])
        elif "foot" in low or "ankle" in low:
            ankle_ys.append(joints_box[i, 1])
    if toe_ys and ankle_ys and float(np.mean(toe_ys)) < float(np.mean(ankle_ys)) - 5.0:
        verts_box[:, 0] = 1000.0 - verts_box[:, 0]
        verts_box[:, 1] = 1000.0 - verts_box[:, 1]
        joints_box[:, 0] = 1000.0 - joints_box[:, 0]
        joints_box[:, 1] = 1000.0 - joints_box[:, 1]
        norm_meta["flipped_180"] = True

    # Decide which joints to keep (drop fingers/face/tiny end-effectors first)
    keep_mask = np.ones(J_orig, dtype=bool)
    for i in order_orig:
        if i == root_idx:
            continue
        if _FINGER_PAT.search(jnames_raw[i]):
            keep_mask[i] = False
        elif not keep_mask[parents_orig[i]]:
            # If parent was pruned, drop descendants too
            keep_mask[i] = False

    # Collapse zero/micro-length bones (< 10 box units) except root
    for i in order_orig:
        if i == root_idx or not keep_mask[i]:
            continue
        p = int(parents_orig[i])
        while p >= 0 and not keep_mask[p]:
            p = int(parents_orig[p])
        if p >= 0 and float(np.linalg.norm(joints_box[i] - joints_box[p])) < 10.0:
            keep_mask[i] = False

    # If still > max_joints, prune deepest leaf nodes iteratively
    if int(keep_mask.sum()) > max_joints:
        depths = np.zeros(J_orig, dtype=np.int32)
        for i in order_orig:
            p = int(parents_orig[i])
            depths[i] = depths[p] + 1 if p >= 0 else 0
        while int(keep_mask.sum()) > max_joints:
            kept_set = set(np.nonzero(keep_mask)[0].tolist())
            # Find leaves among kept joints
            has_kept_child = {i: False for i in kept_set}
            for i in kept_set:
                p = int(parents_orig[i])
                while p >= 0 and not keep_mask[p]:
                    p = int(parents_orig[p])
                if p in has_kept_child:
                    has_kept_child[p] = True
            leaves = [i for i, hc in has_kept_child.items() if not hc and i != root_idx]
            if not leaves:
                break
            # Drop leaf with highest depth (or shortest bone)
            drop = max(leaves, key=lambda idx: (depths[idx], -float(np.linalg.norm(joints_box[idx] - joints_box[max(0, int(parents_orig[idx]))]))))
            keep_mask[drop] = False

    kept_orig = [i for i in order_orig if keep_mask[i]]
    if len(kept_orig) < 6 or len(kept_orig) > max_joints:
        return None
    orig_to_new = {orig: new for new, orig in enumerate(kept_orig)}

    # Build ancestor map for every original joint -> surviving new index (for weight folding!)
    fold_map = np.zeros(J_orig, dtype=np.int64)
    for i in range(J_orig):
        cur = i
        while cur >= 0 and cur not in orig_to_new:
            cur = int(parents_orig[cur])
        fold_map[i] = orig_to_new.get(cur, 0)

    J_new = len(kept_orig)
    new_joints = joints_box[kept_orig]
    new_parents = np.full(J_new, -1, dtype=np.int64)
    new_names: list[str] = []
    new_roles: list[str] = []
    slot_to_idx: dict[str, int] = {}

    for new_i, orig_i in enumerate(kept_orig):
        p = int(parents_orig[orig_i])
        while p >= 0 and p not in orig_to_new:
            p = int(parents_orig[p])
        new_parents[new_i] = orig_to_new[p] if p >= 0 else -1
        raw_nm = jnames_raw[orig_i]
        role, slot = infer_joint_role_and_slot(raw_nm, is_root=(new_i == 0))
        # Clean concise readable name
        clean_nm = slot if slot and slot not in slot_to_idx else re.sub(r"[^a-zA-Z0-9_]+", "_", raw_nm.replace("mixamorig_", "").replace("mixamorig:", "")).strip("_").lower()
        if not clean_nm:
            clean_nm = f"{role}_{new_i}"
        new_names.append(clean_nm)
        new_roles.append(role)
        if slot and slot not in slot_to_idx:
            slot_to_idx[slot] = new_i

    # Fold sparse COO skinning weights onto surviving joints & renormalize rows
    sw_row = np.asarray(item["skinning_weights_row"], dtype=np.int64)
    sw_col = fold_map[np.asarray(item["skinning_weights_col"], dtype=np.int64)]
    sw_val = np.asarray(item["skinning_weights_value"], dtype=np.float64)
    # Aggregate duplicate (row, col) pairs & normalize per vertex
    V = len(verts_box)
    dense_w = np.zeros((V, J_new), dtype=np.float64)
    np.add.at(dense_w, (sw_row, sw_col), sw_val)
    row_sums = dense_w.sum(axis=1, keepdims=True)
    bad_rows = (row_sums[:, 0] < 1e-4)
    if np.any(bad_rows):
        # Nearest joint fallback for any unweighted vertex
        D = np.linalg.norm(verts_box[bad_rows, None, :] - new_joints[None, :, :], axis=-1)
        nearest = D.argmin(axis=1)
        dense_w[bad_rows, nearest] = 1.0
        row_sums = dense_w.sum(axis=1, keepdims=True)
    dense_w /= np.maximum(row_sums, 1e-12)
    nz_r, nz_c = np.nonzero(dense_w > 1e-4)
    nz_v = dense_w[nz_r, nz_c]

    return {
        "uuid": str(item.get("uuid", "")),
        "vertices": verts_box,
        "faces": faces,
        "joints": new_joints,
        "parents": new_parents,
        "names": new_names,
        "roles": new_roles,
        "slot_to_idx": slot_to_idx,
        "sw_row": nz_r.astype(np.int32),
        "sw_col": nz_c.astype(np.int32),
        "sw_val": nz_v.astype(np.float64),
        "char_height_box": norm_meta["char_height_box"],
    }


# ---------------------------------------------------------------------------
# 2. Pure-NumPy glTF skeleton animation loader (codepawl skeleton/*.glb)
# ---------------------------------------------------------------------------

_COMP_DTYPE = {
    5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16,
    5125: np.uint32, 5126: np.float32,
}
_TYPE_COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _read_accessor(gltf: Any, bin_blob: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf.accessors[acc_idx]
    bv = gltf.bufferViews[acc.bufferView]
    dtype = _COMP_DTYPE[acc.componentType]
    ncomp = _TYPE_COUNT[acc.type]
    offset = (bv.byteOffset or 0) + (acc.byteOffset or 0)
    stride = bv.byteStride
    item_bytes = np.dtype(dtype).itemsize * ncomp
    if not stride or stride == item_bytes:
        arr = np.frombuffer(bin_blob, dtype=dtype, count=acc.count * ncomp, offset=offset)
        arr = arr.reshape(acc.count, ncomp) if ncomp > 1 else arr.reshape(acc.count)
    else:
        out = np.empty((acc.count, ncomp), dtype=dtype)
        for i in range(acc.count):
            pos = offset + i * stride
            out[i] = np.frombuffer(bin_blob, dtype=dtype, count=ncomp, offset=pos)
        arr = out if ncomp > 1 else out[:, 0]
    arr = arr.astype(np.float64)
    if acc.normalized:
        if acc.componentType == 5122:
            arr = np.maximum(arr / 32767.0, -1.0)
        elif acc.componentType == 5123:
            arr = arr / 65535.0
        elif acc.componentType == 5120:
            arr = np.maximum(arr / 127.0, -1.0)
        elif acc.componentType == 5121:
            arr = arr / 255.0
    return arr


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert glTF quaternion [x, y, z, w] -> 3x3 rotation matrix."""
    x, y, z, w = q
    n = float(np.sqrt(x * x + y * y + z * z + w * w))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _trs_to_mat(t: np.ndarray, r_xyzw: np.ndarray, s: np.ndarray) -> np.ndarray:
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = _quat_to_mat(r_xyzw) * s[None, :]
    M[:3, 3] = t
    return M


def _slerp(q0: np.ndarray, q1: np.ndarray, u: float) -> np.ndarray:
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        q = q0 + u * (q1 - q0)
        return q / max(float(np.linalg.norm(q)), 1e-12)
    th0 = np.arccos(np.clip(dot, -1.0, 1.0))
    s0 = np.sin((1.0 - u) * th0) / np.sin(th0)
    s1 = np.sin(u * th0) / np.sin(th0)
    return s0 * q0 + s1 * q1


def load_glb_skeleton_animation(glb_path: str | Path, sample_fps: float = 12.0, max_seconds: float = 12.0) -> dict[str, Any]:
    """Load an uncompressed glTF/GLB skeleton animation into world-space joint positions (T, J, 3) in Z-up."""
    from pygltflib import GLTF2

    gltf = GLTF2().load(str(glb_path))
    blob = gltf.binary_blob()
    nodes = gltf.nodes or []
    N = len(nodes)
    parents = np.full(N, -1, dtype=np.int64)
    for pi, node in enumerate(nodes):
        for ci in (node.children or []):
            parents[ci] = pi

    rest_t = np.zeros((N, 3), dtype=np.float64)
    rest_r = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (N, 1))
    rest_s = np.ones((N, 3), dtype=np.float64)
    for i, node in enumerate(nodes):
        if node.translation is not None:
            rest_t[i] = node.translation
        if node.rotation is not None:
            rest_r[i] = node.rotation
        if node.scale is not None:
            rest_s[i] = node.scale

    if not gltf.animations:
        raise ValueError(f"No animations in {glb_path}")
    anim = gltf.animations[0]

    channels: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
    t_max = 0.0
    for ch in anim.channels:
        if ch.target.node is None or ch.target.path not in ("translation", "rotation", "scale"):
            continue
        samp = anim.samplers[ch.sampler]
        times = _read_accessor(gltf, blob, samp.input)
        vals = _read_accessor(gltf, blob, samp.output)
        if samp.interpolation == "CUBICSPLINE":
            vals = vals.reshape(len(times), 3, -1)[:, 1, :]
        if len(times) > 0:
            t_max = max(t_max, float(times[-1]))
            channels[(int(ch.target.node), ch.target.path)] = (times, vals)

    dur = min(t_max, max_seconds)
    if dur < 0.2:
        raise ValueError(f"Clip too short: {dur}s")
    sample_times = np.arange(0.0, dur + 1e-6, 1.0 / sample_fps)
    T = len(sample_times)

    # Topological node order (support forest if multiple roots exist)
    children: list[list[int]] = [[] for _ in range(N)]
    for i, p in enumerate(parents):
        if p >= 0:
            children[int(p)].append(i)
    order: list[int] = []
    q = [i for i in range(N) if parents[i] < 0]
    while q:
        u = q.pop(0)
        order.append(u)
        q.extend(children[u])

    world_pos = np.zeros((T, N, 3), dtype=np.float64)
    for ti, tv in enumerate(sample_times):
        mats = [np.eye(4, dtype=np.float64) for _ in range(N)]
        for ni in order:
            t_v = rest_t[ni].copy()
            r_v = rest_r[ni].copy()
            s_v = rest_s[ni].copy()
            for path, target_var in (("translation", "t"), ("rotation", "r"), ("scale", "s")):
                key = (ni, path)
                if key not in channels:
                    continue
                ct, cv = channels[key]
                idx = int(np.searchsorted(ct, tv, side="right")) - 1
                idx = max(0, min(len(ct) - 1, idx))
                if idx == len(ct) - 1 or ct[idx + 1] <= ct[idx]:
                    val = cv[idx]
                else:
                    u = float((tv - ct[idx]) / (ct[idx + 1] - ct[idx]))
                    val = _slerp(cv[idx], cv[idx + 1], u) if path == "rotation" else (1.0 - u) * cv[idx] + u * cv[idx + 1]
                if target_var == "t":
                    t_v = val
                elif target_var == "r":
                    r_v = val
                else:
                    s_v = val
            local = _trs_to_mat(t_v, r_v, s_v)
            p = int(parents[ni])
            mats[ni] = mats[p] @ local if p >= 0 else local
            world_pos[ti, ni] = mats[ni][:3, 3]

    # Convert glTF Y-up (+Y up, +Z forward) -> Z-up (+Z up, +Y forward, +X right)
    # Wait: check world_pos axis span; glTF is strictly Y-up
    z_up = np.stack([world_pos[..., 0], world_pos[..., 2], world_pos[..., 1]], axis=-1)
    names = [n.name or f"node_{i}" for i, n in enumerate(nodes)]

    # Build canonical slot map for this mocap skeleton
    slot_to_idx: dict[str, int] = {}
    for i, nm in enumerate(names):
        _, slot = infer_joint_role_and_slot(nm, is_root=(parents[i] < 0))
        # Special handling for 100STYLE where RightShoulder=upper_arm and RightCollar=shoulder
        low = nm.lower()
        if "collar" in low:
            slot = f"{_side_prefix(low)}shoulder"
        elif low in ("rightshoulder", "leftshoulder") and any("collar" in x.lower() for x in names):
            slot = f"{_side_prefix(low)}upper_arm"
        elif low in ("righthip", "lefthip"):
            slot = f"{_side_prefix(low)}thigh"
        if slot and slot not in slot_to_idx:
            slot_to_idx[slot] = i

    return {
        "times": sample_times,
        "fps": sample_fps,
        "world_pos": z_up,
        "names": names,
        "parents": parents,
        "slot_to_idx": slot_to_idx,
    }


def select_best_action_window(
    world_pos: np.ndarray,
    fps: float,
    num_keyframes: int = 6,
    window_s: float = 1.8,
) -> tuple[np.ndarray, list[float]]:
    """Select the highest-energy window of duration window_s (removing horizontal global drift) and sample K keyframes."""
    T = len(world_pos)
    win_frames = max(num_keyframes, int(round(window_s * fps)))
    if T <= win_frames:
        sub = world_pos.copy()
    else:
        # Score each window by pose velocity (relative to root!) so we pick active walking/swinging, not standing around
        rel = world_pos - world_pos[:, 0:1, :]
        vel = np.linalg.norm(np.diff(rel, axis=0), axis=-1).mean(axis=1)  # (T-1,)
        csum = np.concatenate([[0.0], np.cumsum(vel)])
        energies = csum[win_frames:] - csum[:-win_frames]
        best_start = int(np.argmax(energies))
        sub = world_pos[best_start : best_start + win_frames].copy()

    # Sample K evenly spaced keyframes
    idxs = np.linspace(0, len(sub) - 1, num_keyframes).round().astype(int)
    kfs = sub[idxs]
    ts = [round(float(i / max(num_keyframes - 1, 1)), 3) for i in range(num_keyframes)]
    return kfs, ts


def retarget_mocap_to_axl(
    axl_char: dict[str, Any],
    mocap_kfs: np.ndarray,
    mocap_slot_to_idx: dict[str, int],
    mocap_parents: np.ndarray,
    remove_horizontal_root_travel: bool = True,
) -> tuple[np.ndarray, list[list[int]], list[bool]]:
    """Proportion-preserving direction retargeting from mocap 3D keyframes (K, J_m, 3) -> AXL character (K, J_c, 3).

    - Preserves exact character rest-pose bone lengths (zero rubber stretching!).
    - Aligns facing direction (+Y) using mocap's initial frame hip/shoulder forward vector.
    - Grounds every keyframe cleanly at Z=0 and computes stance foot contact IDs.
    - Returns (kf_pos: (K, J_c, 3), contacts_per_kf, active_joint_mask).
    """
    K = len(mocap_kfs)
    rest_pos = axl_char["joints"]
    parents = axl_char["parents"]
    roles = axl_char["roles"]
    c_slots = axl_char["slot_to_idx"]
    J_c = len(rest_pos)
    order, _ = topological_order(parents)
    rest_lens = compute_bone_lengths(rest_pos, parents)

    # Rotate mocap sequence in XY plane so frame-0 torso faces +Y (matching canonical character orientation)
    m = mocap_kfs.copy()
    if "left_thigh" in mocap_slot_to_idx and "right_thigh" in mocap_slot_to_idx:
        l_hip = m[0, mocap_slot_to_idx["left_thigh"]]
        r_hip = m[0, mocap_slot_to_idx["right_thigh"]]
        right_vec = r_hip - l_hip
        right_vec[2] = 0.0
        if np.linalg.norm(right_vec) > 1e-4:
            # In canonical coordinates, character right = -X or +X?
            # Check character's own left/right hip X ordering so we match exact L/R parity!
            if "left_thigh" in c_slots and "right_thigh" in c_slots:
                c_right = rest_pos[c_slots["right_thigh"]] - rest_pos[c_slots["left_thigh"]]
                c_ang = np.arctan2(c_right[1], c_right[0])
            else:
                c_ang = 0.0
            m_ang = np.arctan2(right_vec[1], right_vec[0])
            d_ang = c_ang - m_ang
            ca, sa = np.cos(d_ang), np.sin(d_ang)
            Rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
            m = (m - m[0:1, 0:1, :]) @ Rz.T

    # Estimate scale factor between mocap height and character height
    m_h = max(float(m[0, :, 2].max() - m[0, :, 2].min()), 1e-3)
    c_h = max(float(rest_pos[:, 2].max() - rest_pos[:, 2].min()), 100.0)
    scale = c_h / m_h

    # Reverse lookup: character joint index -> canonical slot
    c_idx_to_slot = {idx: slot for slot, idx in c_slots.items()}
    # Parent slot mapping for direction retargeting
    slot_parent_pref = {
        "spine": "hips", "chest": "spine", "neck": "chest", "head": "neck",
        "left_shoulder": "chest", "left_upper_arm": "left_shoulder", "left_forearm": "left_upper_arm", "left_hand": "left_forearm",
        "right_shoulder": "chest", "right_upper_arm": "right_shoulder", "right_forearm": "right_upper_arm", "right_hand": "right_forearm",
        "left_thigh": "hips", "left_knee": "left_thigh", "left_foot": "left_knee", "left_toe": "left_foot",
        "right_thigh": "hips", "right_knee": "right_thigh", "right_foot": "right_knee", "right_toe": "right_foot",
    }

    m_root_idx = mocap_slot_to_idx.get("hips", 0)
    m_root0 = m[0, m_root_idx].copy()

    out_kfs = np.zeros((K, J_c, 3), dtype=np.float64)
    foot_indices = [i for i, r in enumerate(roles) if r in ("foot", "toe")]

    for k in range(K):
        posed = np.zeros((J_c, 3), dtype=np.float64)
        rot_accum = [np.eye(3, dtype=np.float64) for _ in range(J_c)]

        for ci in order:
            p = int(parents[ci])
            if p < 0:
                delta = (m[k, m_root_idx] - m_root0) * scale
                if remove_horizontal_root_travel:
                    delta[0] *= 0.25   # keep natural hip sway, remove long walking drift out of frame
                    delta[1] *= 0.25
                posed[ci] = rest_pos[ci] + delta
                continue

            slot = c_idx_to_slot.get(ci)
            # Try direct bone direction transfer from mocap if both this slot and its parent slot exist in mocap
            par_slot = c_idx_to_slot.get(p) or (slot_parent_pref.get(slot) if slot else None)
            if slot and par_slot and slot in mocap_slot_to_idx and par_slot in mocap_slot_to_idx:
                mi = mocap_slot_to_idx[slot]
                mp = mocap_slot_to_idx[par_slot]
                v_m = m[k, mi] - m[k, mp]
                vn = float(np.linalg.norm(v_m))
                if vn > 1e-5:
                    dir_w = v_m / vn
                    posed[ci] = posed[p] + dir_w * rest_lens[ci]
                    v_rest = rest_pos[ci] - rest_pos[p]
                    rot_accum[ci] = rotation_between_vectors(v_rest, dir_w)
                    continue

            # Secondary / unmapped chains (ears, tail, cloth, extra spine): follow parent rotation + gentle follow-through!
            v_rest = rest_pos[ci] - rest_pos[p]
            v_rot = rot_accum[p] @ v_rest
            if roles[ci] in ("tail", "ear", "cloth", "wing"):
                # Add natural phase-lagged secondary sway proportional to root motion
                sway = 0.08 * np.sin(2.0 * np.pi * (k / max(K - 1, 1)) + 0.7)
                v_rot = v_rot + np.array([sway * rest_lens[ci], 0.0, 0.04 * np.cos(2.0 * np.pi * k / max(K - 1, 1)) * rest_lens[ci]])
                v_rot = v_rot / max(float(np.linalg.norm(v_rot)), 1e-6) * rest_lens[ci]
            posed[ci] = posed[p] + v_rot
            rot_accum[ci] = rot_accum[p]

        # Enforce exact rigid lengths & ground cleanly at Z=0 using actual mesh skinning check
        posed = project_rigid_bone_lengths(rest_pos, posed, parents)
        R_k, t_k = compute_bone_transforms(rest_pos, posed, parents)
        pv = skin_vertices_sparse_csr(axl_char["vertices"], axl_char["sw_row"], axl_char["sw_col"], axl_char["sw_val"], R_k, t_k)
        min_z = float(pv[:, 2].min())
        # Keep feet on ground for locomotion (or lift if penetrating Z<0)
        if min_z < 0.0 or min_z < 28.0:
            posed[:, 2] -= min_z
        out_kfs[k] = posed

    # Detect foot contacts per keyframe (foot within 25 box units of its lowest Z across the clip)
    contacts_per_kf: list[list[int]] = []
    if foot_indices:
        min_foot_z = out_kfs[:, foot_indices, 2].min(axis=0)
        for k in range(K):
            cs = [fi for idx_f, fi in enumerate(foot_indices) if out_kfs[k, fi, 2] <= min_foot_z[idx_f] + 22.0]
            contacts_per_kf.append(cs)
    else:
        contacts_per_kf = [[] for _ in range(K)]

    # Mark joints whose displacement exceeds 1.5% of height as active
    disp = np.linalg.norm(out_kfs - out_kfs[0:1], axis=-1).max(axis=0)
    active = [bool(d > 10.0) for d in disp]
    active[0] = True
    return out_kfs, contacts_per_kf, active


# ---------------------------------------------------------------------------
# 3. Multi-topology procedural animator (for quadrupeds, winged, tailed, arbitrary rigs!)
# ---------------------------------------------------------------------------

PROCEDURAL_CREATURE_ACTIONS = [
    ("idle_breathe", "gentle idle breathing with subtle weight shift and secondary tail/ear sway", True),
    ("greeting_wave", "cheerful greeting wave lifting the right limb with head tilt and body sway", True),
    ("happy_hop", "playful bounce and hop in place with anticipation crouch and landing recovery", True),
    ("attack_swipe", "energetic forward strike and swipe with torso twist wind-up and follow-through", False),
    ("look_around", "curious head and torso turn looking left then right with secondary motion", True),
    ("tail_wing_flourish", "expressive full-body flourish waving limbs, wings, and tail", True),
]


def synthesize_procedural_motion(
    axl_char: dict[str, Any],
    action_key: str,
    num_keyframes: int = 6,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, list[list[int]], list[bool], bool]:
    """Generate physically grounded, non-penetrating 3D keyframe motion for ANY arbitrary skeleton topology."""
    if rng is None:
        rng = np.random.default_rng(0)
    rest = axl_char["joints"]
    parents = axl_char["parents"]
    roles = axl_char["roles"]
    names = axl_char["names"]
    J = len(rest)
    order, _ = topological_order(parents)
    rest_lens = compute_bone_lengths(rest, parents)
    loop = action_key != "attack_swipe"
    K = num_keyframes
    ts = np.linspace(0.0, 1.0, K)

    amp = float(rng.uniform(0.85, 1.15))
    out_kfs = np.zeros((K, J, 3), dtype=np.float64)

    for k, tv in enumerate(ts):
        phase = 2.0 * np.pi * tv
        s = np.sin(phase)
        c = np.cos(phase)
        posed = rest.copy()
        rot_accum = [np.eye(3, dtype=np.float64) for _ in range(J)]

        for i in order:
            p = int(parents[i])
            role = roles[i]
            low = names[i].lower()
            is_right = "right" in low or rest[i, 0] > 520.0
            is_left = "left" in low or rest[i, 0] < 480.0

            if p < 0:
                if action_key == "happy_hop":
                    # Crouch at t=0.2, peak air at t=0.5, land at t=0.8
                    hop_z = (-45.0 * np.sin(phase) if tv < 0.35 else 95.0 * max(0.0, np.sin(np.pi * (tv - 0.3) / 0.45))) * amp
                    posed[i, 2] += hop_z
                elif action_key == "attack_swipe":
                    posed[i, 1] += (45.0 * np.sin(np.pi * tv) - 15.0 * np.sin(2 * np.pi * tv)) * amp
                    posed[i, 2] -= 25.0 * np.sin(np.pi * tv)
                else:
                    posed[i, 2] += 12.0 * s * amp
                    posed[i, 0] += 10.0 * s * amp
                continue

            # Compute local bone Euler deflection (rx=pitch, ry=roll, rz=yaw in radians)
            rx = ry = rz = 0.0
            if role in ("spine", "chest"):
                if action_key == "attack_swipe":
                    rz = (0.45 * np.sin(2.0 * np.pi * tv - 0.4)) * amp
                    rx = 0.20 * np.sin(np.pi * tv) * amp
                elif action_key == "look_around":
                    rz = 0.35 * s * amp
                elif action_key == "happy_hop":
                    rx = 0.25 * (-s) * amp
                else:
                    rx = 0.08 * s * amp
            elif role in ("neck", "head"):
                if action_key == "look_around":
                    rz = 0.55 * s * amp
                    rx = 0.12 * c * amp
                elif action_key == "greeting_wave":
                    ry = 0.18 * s * amp
                else:
                    rx = 0.10 * s * amp
            elif role in ("upper_arm", "forearm", "hand", "limb") and rest[i, 2] > rest[0, 2]:
                if action_key == "greeting_wave" and is_right:
                    ry = (-0.95 - 0.35 * np.sin(2.0 * phase)) * amp if role == "upper_arm" else -0.45 * np.sin(2.0 * phase) * amp
                    rx = 0.45 * amp
                elif action_key == "attack_swipe" and is_right:
                    rx = (1.15 * np.sin(np.pi * tv - 0.3)) * amp
                    rz = (-0.75 * np.cos(np.pi * tv)) * amp
                elif action_key in ("happy_hop", "tail_wing_flourish"):
                    ry = (-0.65 * abs(s) if is_right else 0.65 * abs(s)) * amp
                    rx = 0.30 * s * amp
                else:
                    rx = (0.18 * s if is_left else -0.18 * s) * amp
            elif role == "wing":
                ry = (0.75 * s if is_right else -0.75 * s) * amp
            elif role == "tail":
                rz = 0.55 * np.sin(phase + 0.5) * amp
                rx = 0.20 * c * amp
            elif role == "ear":
                rx = 0.30 * np.sin(phase - 0.4) * amp
            elif role in ("thigh", "knee") and action_key == "happy_hop":
                rx = (-0.35 * max(0.0, -s) if role == "thigh" else 0.55 * max(0.0, -s)) * amp

            # Build rotation matrix R_local = Rz @ Ry @ Rx
            cx, sx = np.cos(rx), np.sin(rx)
            cy, sy = np.cos(ry), np.sin(ry)
            cz, sz = np.cos(rz), np.sin(rz)
            Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
            Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
            R_world = rot_accum[p] @ (Rz @ Ry @ Rx)
            rot_accum[i] = R_world
            v_rest = rest[i] - rest[p]
            v_new = R_world @ v_rest
            posed[i] = posed[p] + v_new / max(float(np.linalg.norm(v_new)), 1e-6) * rest_lens[i]

        posed = project_rigid_bone_lengths(rest, posed, parents)
        R_k, t_k = compute_bone_transforms(rest, posed, parents)
        pv = skin_vertices_sparse_csr(axl_char["vertices"], axl_char["sw_row"], axl_char["sw_col"], axl_char["sw_val"], R_k, t_k)
        min_z = float(pv[:, 2].min())
        if action_key != "happy_hop":
            posed[:, 2] -= min_z
        elif min_z < 0.0:
            posed[:, 2] -= min_z
        out_kfs[k] = posed

    foot_indices = [i for i, r in enumerate(roles) if r in ("foot", "toe")]
    if not foot_indices:
        # Lowest leaf joints act as ground contacts
        foot_indices = [int(i) for i in np.argsort(rest[:, 2])[:2]]
    min_fz = out_kfs[:, foot_indices, 2].min(axis=0)
    contacts_per_kf = [
        [fi for idx_f, fi in enumerate(foot_indices) if out_kfs[k, fi, 2] <= min_fz[idx_f] + 20.0]
        for k in range(K)
    ]
    disp = np.linalg.norm(out_kfs - out_kfs[0:1], axis=-1).max(axis=0)
    active = [bool(d > 8.0) for d in disp]
    active[0] = True
    return out_kfs, contacts_per_kf, active, loop


# ---------------------------------------------------------------------------
# 4. AI-video visual augmentation for filmstrips (video2rig-mac sim-to-real)
# ---------------------------------------------------------------------------

def augment_filmstrip_for_ai_video_transfer(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Apply subtle AI-video-like degradations (color/contrast drift, mild softness, JPEG/noise)."""
    out = img.copy()
    if rng.random() < 0.65:
        out = ImageEnhance.Brightness(out).enhance(float(rng.uniform(0.90, 1.10)))
        out = ImageEnhance.Contrast(out).enhance(float(rng.uniform(0.90, 1.12)))
        out = ImageEnhance.Color(out).enhance(float(rng.uniform(0.85, 1.15)))
    if rng.random() < 0.45:
        out = out.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 0.9))))
    if rng.random() < 0.40:
        arr = np.asarray(out, dtype=np.float32)
        noise = rng.normal(0.0, float(rng.uniform(1.5, 4.5)), size=arr.shape)
        out = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))
    return out
