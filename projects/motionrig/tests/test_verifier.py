"""Unit tests for MotionRig schema, pure-NumPy kinematics/LBS, orthographic rasterizer, and 3D physics verifier."""
from __future__ import annotations

import unittest
import numpy as np

from projects.motionrig.kinematics import (
    compute_bone_transforms,
    compute_proximity_skinning_weights,
    interpolate_keyframes_catmull_rom,
    project_rigid_bone_lengths,
    skin_vertices_lbs,
    topological_order,
)
from projects.motionrig.raster import make_motion_filmstrip, make_rest_sheet, rasterize_orthographic, silhouette_iou
from projects.motionrig.schema import parse_prediction, serialize_prediction
from projects.motionrig.verifier import verify_prediction


def _make_capsule_biped():
    """Construct a synthetic 11-joint biped mesh + ground-truth skeleton + walk motion in [0..1000]^3."""
    joints = [
        {"id": 0, "name": "hips", "role": "root", "parent": -1, "pos": [500, 500, 380], "lim": [180, 180, 180], "stiff": 0.6, "active": True},
        {"id": 1, "name": "spine", "role": "spine", "parent": 0, "pos": [500, 500, 520], "lim": [30, 20, 20], "stiff": 0.5, "active": True},
        {"id": 2, "name": "head", "role": "head", "parent": 1, "pos": [500, 505, 690], "lim": [40, 40, 30], "stiff": 0.85, "active": True},
        {"id": 3, "name": "left_shoulder", "role": "shoulder", "parent": 1, "pos": [420, 500, 560], "lim": [110, 40, 100], "stiff": 0.5, "active": True},
        {"id": 4, "name": "left_hand", "role": "hand", "parent": 3, "pos": [380, 500, 390], "lim": [110, 30, 30], "stiff": 0.6, "active": True},
        {"id": 5, "name": "right_shoulder", "role": "shoulder", "parent": 1, "pos": [580, 500, 560], "lim": [110, 40, 100], "stiff": 0.5, "active": True},
        {"id": 6, "name": "right_hand", "role": "hand", "parent": 5, "pos": [620, 500, 390], "lim": [110, 30, 30], "stiff": 0.6, "active": True},
        {"id": 7, "name": "left_knee", "role": "knee", "parent": 0, "pos": [460, 515, 200], "lim": [120, 15, 10], "stiff": 0.6, "active": True},
        {"id": 8, "name": "left_foot", "role": "foot", "parent": 7, "pos": [460, 505, 10], "lim": [50, 20, 20], "stiff": 0.8, "active": True},
        {"id": 9, "name": "right_knee", "role": "knee", "parent": 0, "pos": [540, 515, 200], "lim": [120, 15, 10], "stiff": 0.6, "active": True},
        {"id": 10, "name": "right_foot", "role": "foot", "parent": 9, "pos": [540, 505, 10], "lim": [50, 20, 20], "stiff": 0.8, "active": True},
    ]
    rest_pos = np.array([j["pos"] for j in joints], dtype=np.float64)
    parents = np.array([j["parent"] for j in joints], dtype=np.int64)

    # Build simple box tubes around each bone segment
    verts = []
    faces = []
    for i, p in enumerate(parents):
        a = rest_pos[p] if p >= 0 else rest_pos[i] - np.array([0, 0, 30])
        b = rest_pos[i]
        r = 35.0 if i in (0, 1, 2) else 22.0
        base_v = len(verts)
        for end in (a, b):
            for dx in (-r, r):
                for dy in (-r, r):
                    verts.append([end[0] + dx, end[1] + dy, max(0.0, end[2])])
        # 8 vertices of a cuboid -> 12 triangles
        quads = [
            (0, 1, 3, 2), (4, 6, 7, 5),
            (0, 4, 5, 1), (2, 3, 7, 6),
            (0, 2, 6, 4), (1, 5, 7, 3),
        ]
        for q0, q1, q2, q3 in quads:
            faces.append([base_v + q0, base_v + q1, base_v + q2])
            faces.append([base_v + q0, base_v + q2, base_v + q3])
    verts_arr = np.array(verts, dtype=np.float64)
    faces_arr = np.array(faces, dtype=np.int64)

    # Construct a 5-keyframe valid walk cycle (looping cleanly, feet never below Z=0)
    kfs = []
    phases = [0.0, 0.25, 0.5, 0.75, 1.0]
    for ph in phases:
        a = 2.0 * np.pi * ph
        pos = rest_pos.copy()
        pos[4, 1] += 80.0 * np.sin(a)        # left arm swing
        pos[6, 1] -= 80.0 * np.sin(a)        # right arm swing
        # Left leg forward/lift
        pos[7, 1] += 45.0 * np.sin(a)
        pos[8, 1] += 65.0 * np.sin(a)
        pos[8, 2] += max(0.0, 55.0 * np.sin(a))
        # Right leg opposite phase
        pos[9, 1] -= 45.0 * np.sin(a)
        pos[10, 1] -= 65.0 * np.sin(a)
        pos[10, 2] += max(0.0, -55.0 * np.sin(a))
        pos = project_rigid_bone_lengths(rest_pos, pos, parents, contacts=[8, 10], floor_z=5.0)
        contacts = [8] if np.sin(a) <= 0 else [10]
        kfs.append({"t": ph, "contacts": contacts, "pos": pos.tolist()})

    motion = {"fps": 24, "duration_s": 1.5, "loop": True, "keyframes": kfs}
    return joints, rest_pos, parents, verts_arr, faces_arr, motion


class TestMotionRigVerifier(unittest.TestCase):
    def test_perfect_prediction_scores_high(self) -> None:
        joints, rest_pos, parents, verts, faces, motion = _make_capsule_biped()
        txt = serialize_prediction(joints, motion)
        pred = parse_prediction(txt)
        self.assertIsNone(pred.parse_error)

        # Render ground-truth masks from LBS deformation
        skin_idx, skin_w = compute_proximity_skinning_weights(verts, rest_pos, parents)
        gt_kfs = np.array([kf["pos"] for kf in motion["keyframes"]], dtype=np.float64)
        f_masks, s_masks, posed_list = [], [], []
        for k in range(len(gt_kfs)):
            R, t = compute_bone_transforms(rest_pos, gt_kfs[k], parents)
            pv = skin_vertices_lbs(verts, skin_idx, skin_w, R, t)
            posed_list.append(pv)
            _, mf = rasterize_orthographic(pv, faces, view="front", size=96, shaded=False)
            _, ms = rasterize_orthographic(pv, faces, view="side", size=96, shaded=False)
            f_masks.append(mf)
            s_masks.append(ms)

        res = verify_prediction(
            pred,
            mesh_vertices=verts,
            mesh_faces=faces,
            gt_rest_joints=rest_pos,
            gt_parents=parents,
            gt_keyframes=gt_kfs,
            gt_front_masks=f_masks,
            gt_side_masks=s_masks,
            expect_motion=True,
            expect_loop=True,
        )
        self.assertTrue(res.valid_tree)
        self.assertGreater(res.composite_score, 85.0, f"Expected >85, got {res.to_dict()}")
        self.assertGreater(res.silhouette_iou_mean or 0.0, 0.98)
        self.assertLess(res.bone_length_drift or 1.0, 0.02)

        # Check sheets render cleanly
        rs = make_rest_sheet(verts, faces, panel_size=128)
        fs = make_motion_filmstrip(posed_list, faces, [kf["t"] for kf in motion["keyframes"]], panel_size=96)
        self.assertEqual(rs.size, (384, 128))
        self.assertEqual(fs.size, (96 * 5, 192))

    def test_broken_physics_scores_much_lower(self) -> None:
        joints, rest_pos, parents, verts, faces, motion = _make_capsule_biped()
        # Inject classic LLM animation failures: floor sinking, stretchy arms, inverted knee!
        bad_motion = {"fps": 24, "duration_s": 1.5, "loop": True, "keyframes": []}
        for kf in motion["keyframes"]:
            p = np.array(kf["pos"], dtype=np.float64)
            p[:, 2] -= 180.0            # sinks 180 units under the floor!
            p[4, 0] -= 300.0            # rubber-stretches left arm!
            p[7, 1] -= 160.0            # bends left knee backwards!
            bad_motion["keyframes"].append({"t": kf["t"], "contacts": kf["contacts"], "pos": p.tolist()})

        good_pred = parse_prediction(serialize_prediction(joints, motion))
        bad_pred = parse_prediction(serialize_prediction(joints, bad_motion))
        gt_kfs = np.array([kf["pos"] for kf in motion["keyframes"]], dtype=np.float64)

        r_good = verify_prediction(good_pred, mesh_vertices=verts, mesh_faces=faces, gt_rest_joints=rest_pos, gt_parents=parents, gt_keyframes=gt_kfs)
        r_bad = verify_prediction(bad_pred, mesh_vertices=verts, mesh_faces=faces, gt_rest_joints=rest_pos, gt_parents=parents, gt_keyframes=gt_kfs)
        self.assertGreater(r_good.composite_score - r_bad.composite_score, 25.0)
        self.assertGreater(r_bad.floor_penetration_share or 0.0, 0.15)
        self.assertGreater(r_bad.bone_length_drift or 0.0, 0.08)

    def test_catmull_rom_and_fenced_json_parser(self) -> None:
        joints, rest_pos, parents, _, _, motion = _make_capsule_biped()
        wrapped = "Here is the rig:\n```json\n" + serialize_prediction(joints, motion) + "\n```\nDone."
        pred = parse_prediction(wrapped)
        self.assertIsNone(pred.parse_error)
        self.assertEqual(len(pred.joints), len(joints))
        self.assertEqual(len(pred.motion.keyframes), 5)

        upsampled = interpolate_keyframes_catmull_rom(
            pred.keyframe_positions,
            np.array([kf.t for kf in pred.motion.keyframes]),
            num_frames=24,
            loop=True,
        )
        self.assertEqual(upsampled.shape, (24, len(joints), 3))
        order, ok = topological_order(parents)
        self.assertTrue(ok)
        self.assertEqual(len(order), len(joints))

    def test_glb_exporter_produces_valid_gltf2_binary(self) -> None:
        import json as _json
        import struct as _struct
        import tempfile
        from pathlib import Path
        from projects.motionrig.export_glb import export_prediction_to_glb

        joints, _, _, verts, faces, motion = _make_capsule_biped()
        pred = parse_prediction(serialize_prediction(joints, motion))
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "biped_walk.glb"
            export_prediction_to_glb(verts, faces, pred, out, fps=24, clip_name="Walk")
            raw = out.read_bytes()
            magic, ver, total = _struct.unpack_from("<III", raw, 0)
            self.assertEqual(magic, 0x46546C67)
            self.assertEqual(ver, 2)
            self.assertEqual(total, len(raw))
            json_len, json_type = _struct.unpack_from("<II", raw, 12)
            self.assertEqual(json_type, 0x4E4F534A)
            gltf = _json.loads(raw[20 : 20 + json_len].decode("utf-8"))
            self.assertEqual(len(gltf["skins"]), 1)
            self.assertEqual(len(gltf["skins"][0]["joints"]), len(joints))
            self.assertEqual(len(gltf["animations"]), 1)
            self.assertGreater(len(gltf["animations"][0]["channels"]), len(joints))


if __name__ == "__main__":
    unittest.main()
