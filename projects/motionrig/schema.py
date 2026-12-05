"""MotionRig unified schema, parsing, and canonical [0..1000]^3 orthographic coordinate helpers."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Canonical normalized box:
#   X in [0, 1000] -> Front view horizontal (character centered at X=500)
#   Y in [0, 1000] -> Side view horizontal (character faces +Y / right in side view, centered at Y=500)
#   Z in [-50, 950] -> Vertical up in BOTH views; Z=0 is strictly the ground plane,
#                      rest mesh spans Z in [0, REST_HEIGHT] (default 750) leaving headroom for jumps/swords.
BOX_SIZE = 1000.0
REST_HEIGHT = 750.0
Z_MIN_VIEW = -50.0
Z_MAX_VIEW = 950.0

VALID_ROLES = frozenset({
    "root", "hips", "pelvis", "spine", "chest", "neck", "head",
    "clavicle", "shoulder", "upper_arm", "forearm", "elbow", "wrist", "hand",
    "hip", "thigh", "upper_leg", "knee", "shin", "lower_leg", "ankle", "foot", "toe",
    "tail", "ear", "wing", "jaw", "cloth", "scarf", "cape", "weapon", "prop", "limb", "auxiliary",
})

SYSTEM_PROMPT = (
    "You are MotionRig, a 3D character rigging and animation specialist. "
    "All coordinates use integers in a calibrated [0..1000] orthographic 3D box: "
    "X is horizontal in FRONT view (center=500), Y is horizontal in SIDE view (character faces +Y right, center=500), "
    "and Z is vertical up with Z=0 at the ground floor (rest height ~750).\n"
    "Output compact single-line JSON ONLY (no markdown, no indentation) matching this exact schema:\n"
    '{"rig":[{"id":0,"name":"hips","role":"root","parent":-1,"pos":[500,500,380],"lim":[180,180,180],"stiff":0.6,"active":true},...],'
    '"motion":{"fps":24,"duration_s":1.8,"loop":true,"keyframes":[{"t":0.0,"contacts":[8,10],"pos":[[x,y,z],...]},...]}}\n'
    'Rules: rig has 10-26 joints forming a single tree (one root with parent=-1); omit "motion" for static_rig; '
    'for animation tasks emit 6 keyframes where each keyframe "pos" has exact length len(rig), keeping constant rest bone lengths and Z>=0 floor contact; '
    'for visual_refine also include "fixes":["..."].\n\n'
    "Reasoning strength: none."
)


@dataclass
class RigJoint:
    id: int
    name: str
    role: str
    parent: int
    pos: np.ndarray          # shape (3,) float64 in [0..1000]
    lim: np.ndarray          # shape (3,) float64 degrees [bend, twist, side]
    stiff: float = 0.5       # [0..1] skinning sharpness / rigidity hint
    active: bool = True      # whether this joint participates in the motion


@dataclass
class Keyframe:
    t: float                 # normalized time in [0, 1]
    contacts: list[int]      # joint ids planted on floor (Z=0)
    pos: np.ndarray          # shape (J, 3) float64 in [0..1000]


@dataclass
class MotionSpec:
    fps: float
    duration_s: float
    loop: bool
    keyframes: list[Keyframe] = field(default_factory=list)


@dataclass
class RigMotionPrediction:
    joints: list[RigJoint]
    motion: MotionSpec | None = None
    fixes: list[str] = field(default_factory=list)
    parse_error: str | None = None

    @property
    def rest_positions(self) -> np.ndarray:
        if not self.joints:
            return np.zeros((0, 3), dtype=np.float64)
        return np.stack([j.pos for j in self.joints], axis=0)

    @property
    def parents(self) -> np.ndarray:
        return np.array([j.parent for j in self.joints], dtype=np.int64)

    @property
    def bone_edges(self) -> list[tuple[int, int]]:
        n = len(self.joints)
        return [(j.parent, idx) for idx, j in enumerate(self.joints) if 0 <= j.parent < n and j.parent != idx]

    @property
    def keyframe_positions(self) -> np.ndarray | None:
        if self.motion is None or not self.motion.keyframes:
            return None
        return np.stack([kf.pos for kf in self.motion.keyframes], axis=0)  # (K, J, 3)


def normalize_mesh_and_joints(
    vertices: np.ndarray,
    joints: np.ndarray,
    up_axis: int = 1,
    forward_axis: int = 2,
    forward_sign: float = 1.0,
    rest_height: float = REST_HEIGHT,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Map arbitrary (vertices, joints) into canonical Z-up [0..1000]^3 box.

    By default Articulation-XL2.0 / glTF is Y-up (+Y up, +Z forward, +X left/right).
    Canonical output has:
      X = horizontal right in front view (centered at 500)
      Y = forward (+Y = facing right in side view, centered at 500)
      Z = up (floor at Z=0, max vertex Z = rest_height if height >= width/depth, else scaled uniformly)
    """
    v = np.asarray(vertices, dtype=np.float64)
    j = np.asarray(joints, dtype=np.float64)
    axes = [0, 1, 2]
    horiz_axis = [a for a in axes if a not in (up_axis, forward_axis)][0]

    def permute(arr: np.ndarray) -> np.ndarray:
        x = arr[..., horiz_axis]
        y = forward_sign * arr[..., forward_axis]
        z = arr[..., up_axis]
        return np.stack([x, y, z], axis=-1)

    vp = permute(v)
    jp = permute(j)
    vmin = vp.min(axis=0)
    vmax = vp.max(axis=0)
    span = np.maximum(vmax - vmin, 1e-6)
    # Fit height to rest_height while also ensuring wide quadrupeds/wings fit inside [100, 900] in X and Y.
    scale = min(rest_height / span[2], 760.0 / max(span[0], span[1]))
    cx = 0.5 * (vmin[0] + vmax[0])
    cy = 0.5 * (vmin[1] + vmax[1])
    z0 = vmin[2]

    def to_box(arr: np.ndarray) -> np.ndarray:
        out = np.empty_like(arr)
        out[..., 0] = (arr[..., 0] - cx) * scale + 500.0
        out[..., 1] = (arr[..., 1] - cy) * scale + 500.0
        out[..., 2] = (arr[..., 2] - z0) * scale
        return out

    meta = {
        "scale": float(scale),
        "center_xy": [float(cx), float(cy)],
        "floor_z_raw": float(z0),
        "char_height_box": float(span[2] * scale),
        "up_axis": up_axis,
        "forward_axis": forward_axis,
        "forward_sign": forward_sign,
    }
    return to_box(vp), to_box(jp), meta


def box_to_panel_uv(
    pts_box: np.ndarray,
    view: str,
    width: int,
    height: int,
) -> np.ndarray:
    """Project canonical [0..1000] 3D points to 2D pixel coords (u, v) in Front or Side orthographic panel."""
    p = np.asarray(pts_box, dtype=np.float64)
    if view == "front":
        u = (p[..., 0] / BOX_SIZE) * width
    elif view == "side":
        u = (p[..., 1] / BOX_SIZE) * width
    elif view == "back":
        u = (1.0 - p[..., 0] / BOX_SIZE) * width
    else:
        raise ValueError(f"Unknown orthographic view: {view}")
    v = (1.0 - (p[..., 2] - Z_MIN_VIEW) / (Z_MAX_VIEW - Z_MIN_VIEW)) * height
    return np.stack([u, v], axis=-1)


def serialize_prediction(
    joints: list[dict[str, Any]],
    motion: dict[str, Any] | None = None,
    fixes: list[str] | None = None,
) -> str:
    """Compact deterministic JSON serialization for SFT/SMPO targets."""
    payload: dict[str, Any] = {
        "rig": [
            {
                "id": int(j["id"]),
                "name": str(j["name"]),
                "role": str(j.get("role", "limb")),
                "parent": int(j["parent"]),
                "pos": [int(round(float(c))) for c in j["pos"]],
                "lim": [int(round(float(c))) for c in j.get("lim", [60, 30, 45])],
                "stiff": round(float(j.get("stiff", 0.5)), 2),
                "active": bool(j.get("active", True)),
            }
            for j in joints
        ]
    }
    if motion is not None:
        payload["motion"] = {
            "fps": int(round(float(motion.get("fps", 24)))),
            "duration_s": round(float(motion.get("duration_s", 2.0)), 2),
            "loop": bool(motion.get("loop", True)),
            "keyframes": [
                {
                    "t": round(float(kf["t"]), 3),
                    "contacts": [int(c) for c in kf.get("contacts", [])],
                    "pos": [[int(round(float(c))) for c in pt] for pt in kf["pos"]],
                }
                for kf in motion["keyframes"]
            ],
        }
    if fixes:
        payload["fixes"] = [str(x) for x in fixes]
    return json.dumps(payload, separators=(",", ":"))


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly extract the final top-level JSON object from model output (stripping reasoning/fences)."""
    s = text.strip()
    # If Muse Glimmer emitted thinking or multiple blocks, prefer fenced JSON or balanced braces from end.
    m = _JSON_FENCE_RE.findall(s)
    if m:
        for cand in reversed(m):
            try:
                obj = json.loads(cand)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # Scan for outermost balanced {...} blocks
    depth = 0
    start = -1
    candidates: list[str] = []
    in_str = False
    esc = False
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                candidates.append(s[start : i + 1])
                start = -1
    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and ("rig" in obj or "motion" in obj):
                return obj
        except json.JSONDecodeError:
            continue
    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    raise ValueError("No valid JSON object found in model output")


def parse_prediction(text: str) -> RigMotionPrediction:
    """Parse raw model output text into a typed RigMotionPrediction."""
    try:
        data = extract_json_object(text)
    except Exception as e:
        return RigMotionPrediction(joints=[], motion=None, parse_error=f"json_extract: {e}")

    raw_rig = data.get("rig")
    if not isinstance(raw_rig, list) or len(raw_rig) == 0:
        return RigMotionPrediction(joints=[], motion=None, parse_error="missing_or_empty_rig")

    joints: list[RigJoint] = []
    id_to_idx: dict[int, int] = {}
    for idx, item in enumerate(raw_rig):
        if not isinstance(item, dict):
            return RigMotionPrediction(joints=[], motion=None, parse_error=f"bad_joint_entry_{idx}")
        pos = item.get("pos")
        if not isinstance(pos, (list, tuple)) or len(pos) != 3:
            return RigMotionPrediction(joints=[], motion=None, parse_error=f"bad_joint_pos_{idx}")
        try:
            pos_arr = np.array([float(pos[0]), float(pos[1]), float(pos[2])], dtype=np.float64)
            if not np.isfinite(pos_arr).all():
                raise ValueError("non-finite pos")
            jid = int(item.get("id", idx))
            parent_raw = int(item.get("parent", -1))
            lim_raw = item.get("lim", [60, 30, 45])
            if not isinstance(lim_raw, (list, tuple)) or len(lim_raw) != 3:
                lim_raw = [60, 30, 45]
            lim_arr = np.clip(np.array([float(x) for x in lim_raw], dtype=np.float64), 0.0, 180.0)
            stiff = float(np.clip(float(item.get("stiff", 0.5)), 0.0, 1.0))
        except Exception as e:
            return RigMotionPrediction(joints=[], motion=None, parse_error=f"bad_joint_num_{idx}: {e}")
        id_to_idx[jid] = idx
        joints.append(
            RigJoint(
                id=jid,
                name=str(item.get("name", f"joint_{idx}")),
                role=str(item.get("role", "limb")).lower(),
                parent=parent_raw,
                pos=pos_arr,
                lim=lim_arr,
                stiff=stiff,
                active=bool(item.get("active", True)),
            )
        )

    # Remap parent IDs -> dense 0..J-1 indices
    for j in joints:
        j.parent = id_to_idx.get(j.parent, -1) if j.parent != -1 else -1

    motion_spec: MotionSpec | None = None
    raw_motion = data.get("motion")
    if isinstance(raw_motion, dict):
        raw_kfs = raw_motion.get("keyframes", [])
        if isinstance(raw_kfs, list) and len(raw_kfs) > 0:
            kfs: list[Keyframe] = []
            J = len(joints)
            for k_i, kf in enumerate(raw_kfs):
                if not isinstance(kf, dict):
                    return RigMotionPrediction(joints=joints, motion=None, parse_error=f"bad_kf_{k_i}")
                kf_pos = kf.get("pos")
                if not isinstance(kf_pos, list) or len(kf_pos) != J:
                    return RigMotionPrediction(
                        joints=joints,
                        motion=None,
                        parse_error=f"kf_{k_i}_joint_count_mismatch: got {len(kf_pos) if isinstance(kf_pos, list) else None}, expected {J}",
                    )
                try:
                    arr = np.array(kf_pos, dtype=np.float64)
                    if arr.shape != (J, 3) or not np.isfinite(arr).all():
                        raise ValueError("bad shape/non-finite")
                    t_val = float(kf.get("t", k_i / max(len(raw_kfs) - 1, 1)))
                    contacts = [id_to_idx[int(c)] for c in kf.get("contacts", []) if int(c) in id_to_idx]
                except Exception as e:
                    return RigMotionPrediction(joints=joints, motion=None, parse_error=f"bad_kf_num_{k_i}: {e}")
                kfs.append(Keyframe(t=t_val, contacts=contacts, pos=arr))
            motion_spec = MotionSpec(
                fps=max(1.0, float(raw_motion.get("fps", 24))),
                duration_s=max(0.1, float(raw_motion.get("duration_s", 2.0))),
                loop=bool(raw_motion.get("loop", True)),
                keyframes=kfs,
            )

    fixes = [str(x) for x in data.get("fixes", [])] if isinstance(data.get("fixes"), list) else []
    return RigMotionPrediction(joints=joints, motion=motion_spec, fixes=fixes, parse_error=None)
