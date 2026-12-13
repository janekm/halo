"""Measure fixed-rig weight fitting on a second motion with corresponding meshes.

Inputs are the trusted MotionRig v1 Arrow test split and AXL2 test shards
from modal_build_dataset. The video task supplies the evaluation clip;
another task on the same character supplies the calibration clip.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
from PIL import Image, ImageDraw

from .export_glb import export_prediction_to_glb
from .kinematics import (
    compute_bone_transforms,
    compute_proximity_skinning_weights,
    interpolate_keyframes_catmull_rom,
    skin_vertices_lbs,
    skin_vertices_sparse_csr,
)
from .motion_skinning import bind_translations, fit_bind_pivots, fit_skin_weights
from .raster import rasterize_orthographic
from .schema import REST_HEIGHT, RigMotionPrediction, parse_prediction
from .verifier import deformation_stretch_metric

logger = logging.getLogger(__name__)


def _clip(row: dict, mesh: dict) -> tuple[RigMotionPrediction, np.ndarray, np.ndarray, np.ndarray]:
    gt = json.loads(row["eval_meta"])["gt_keyframes"]
    messages = json.loads(row["prompt"])
    prediction = parse_prediction(messages[-1]["content"])
    motion = prediction.motion
    if motion is None:
        raise ValueError(f"Motion missing for {row['id']}")
    joints = mesh["joints"]
    parents = mesh["parents"]
    keyframes = np.asarray(gt)
    frame_count = max(12, round(motion.duration_s * 24))
    poses = interpolate_keyframes_catmull_rom(
        keyframes,
        np.array([k.t for k in motion.keyframes]),
        frame_count,
        loop=motion.loop,
    )
    transforms = [compute_bone_transforms(joints, frame, parents) for frame in poses]
    rotations, translations = map(np.stack, zip(*transforms, strict=True))
    vertices = mesh["vertices"]
    target = np.stack(
        [
            skin_vertices_sparse_csr(vertices, mesh["sw_row"], mesh["sw_col"], mesh["sw_val"], r, t)
            for r, t in transforms
        ]
    )
    for joint, pos in zip(prediction.joints, joints, strict=True):
        joint.pos = pos
    for keyframe, coords in zip(motion.keyframes, keyframes, strict=True):
        keyframe.pos = coords
    return prediction, rotations, translations, target


def _stress_test_pivots(
    mesh: dict,
    fit_r: np.ndarray,
    fit_t: np.ndarray,
    eval_r: np.ndarray,
    eval_t: np.ndarray,
    *,
    seed: int,
) -> dict:
    """Compare weight-only, pivot-only, and alternating fits on known pivot errors."""
    vertices, faces = mesh["vertices"], mesh["faces"]
    pivots, parents = mesh["joints"].astype(float), mesh["parents"]
    root = int(np.flatnonzero(parents < 0)[0])
    fit_root = fit_t[:, root] + fit_r[:, root] @ pivots[root]
    eval_root = eval_t[:, root] + eval_r[:, root] @ pivots[root]

    # Perturb every non-root pivot by at most 2% of character height.
    height = float(np.ptp(vertices[:, 2]))
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=pivots.shape)
    shifts = direction / np.linalg.norm(direction, axis=1, keepdims=True)
    shifts *= rng.uniform(0.005, 0.02, (len(pivots), 1)) * height
    shifts[root] = 0
    initial_pivots = pivots + shifts
    indices, initial_weights = compute_proximity_skinning_weights(vertices, initial_pivots, parents)

    def reference(rotations, positions):
        translations = bind_translations(pivots, parents, rotations, positions)
        return np.stack(
            [
                skin_vertices_sparse_csr(vertices, mesh["sw_row"], mesh["sw_col"], mesh["sw_val"], r, t)
                for r, t in zip(rotations, translations, strict=True)
            ]
        )

    fit_target = reference(fit_r, fit_root)
    eval_target = reference(eval_r, eval_root)
    sample = rng.choice(len(vertices), min(768, len(vertices)), replace=False)

    def fit_weights(points):
        return fit_skin_weights(
            vertices,
            indices,
            initial_weights,
            fit_r,
            bind_translations(points, parents, fit_r, fit_root),
            fit_target,
        )

    def fit_pivots(weights):
        return fit_bind_pivots(
            vertices[sample],
            indices[sample],
            weights[sample],
            initial_pivots,
            parents,
            fit_r,
            fit_root,
            fit_target[:, sample],
            max_shift=height * 0.03,
        )

    weights_only = fit_weights(initial_pivots)
    pivots_only = fit_pivots(initial_weights)
    joint_weights = weights_only
    for _ in range(3):
        joint_pivots = fit_pivots(joint_weights)
        joint_weights = fit_weights(joint_pivots)

    results = {}
    for name, points, weights in (
        ("baseline", initial_pivots, initial_weights),
        ("weights_only", initial_pivots, weights_only),
        ("pivots_only", pivots_only, initial_weights),
        ("joint_fit", joint_pivots, joint_weights),
    ):
        translations = bind_translations(points, parents, eval_r, eval_root)
        predicted = np.stack(
            [skin_vertices_lbs(vertices, indices, weights, r, t) for r, t in zip(eval_r, translations, strict=True)]
        )
        results[name] = _metrics(vertices, faces, eval_target, predicted)
        results[name]["pivot_error_height_share"] = float(np.linalg.norm(points - pivots, axis=-1).mean() / height)
    return results


def _metrics(vertices: np.ndarray, faces: np.ndarray, target: np.ndarray, predicted: np.ndarray) -> dict:
    height = max(float(np.ptp(vertices[:, 2])), 1.0)
    errors = np.linalg.norm(predicted - target, axis=-1) / height
    mean_stretch, p95_stretch = deformation_stretch_metric(vertices, list(predicted), faces)
    return {
        "surface_mean_height_share": float(errors.mean()),
        "surface_p95_height_share": float(np.quantile(errors, 0.95)),
        "edge_distortion_mean": mean_stretch,
        "edge_distortion_p95": p95_stretch,
        "displacement_ratio": float(
            np.linalg.norm(predicted - vertices)
            / max(
                np.linalg.norm(target - vertices),
                1e-8,
            )
        ),
    }


def _render_comparison(
    sequences: list[np.ndarray],
    faces: np.ndarray,
    filename: Path,
    caption: str,
) -> None:
    size = 224
    labels = ["Rest-proximity weights", "Motion-fitted weights", "Reference weights"]
    lower = np.min([seq.min(axis=(0, 1)) for seq in sequences], axis=0)
    upper = np.max([seq.max(axis=(0, 1)) for seq in sequences], axis=0)
    center = (lower + upper) / 2
    scale = REST_HEIGHT / max(float(np.max(upper - lower)), 1.0)
    colors = [(212, 166, 138), (127, 197, 183), (178, 192, 212)]
    frames = []
    for index in range(0, len(sequences[0]), 2):
        canvas = Image.new("RGB", (3 * size, 2 * size + 54), (22, 27, 37))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 7), f"{caption.capitalize()}  ·  Same rig and motion", fill="#ebf3fa")
        for col, (label, sequence) in enumerate(zip(labels, sequences, strict=True)):
            x = col * size
            draw.text((x + 12, 28), label, fill="#ebf3fa")
            for row, view in enumerate(("front", "side")):
                points = (sequence[index] - center) * scale + [500, 500, 450]
                rgb, _ = rasterize_orthographic(
                    points,
                    faces,
                    view=view,
                    size=size,
                    shaded=True,
                    bg_rgb=(36, 44, 59),
                    base_rgb=colors[col],
                )
                canvas.paste(Image.fromarray(rgb), (x, 48 + row * size))
        frames.append(canvas)
    frames[0].save(filename, save_all=True, append_images=frames[1:], duration=83, loop=0, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrow-test", type=Path, required=True)
    parser.add_argument("--test-shards", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--visuals", type=int, default=0, help="Render the first N eligible characters")
    parser.add_argument("--visual-character", action="append", default=[], help="Render this exact character ID")
    parser.add_argument("--stress-pivots", action="store_true", help="Run the controlled pivot perturbation ablation")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    with pa.memory_map(str(args.arrow_test)) as source:
        table = pa.ipc.open_stream(source).read_all()
        rows = table.select(
            ["id", "char_uuid", "task_type", "source_motion", "caption", "prompt", "eval_meta"]
        ).to_pylist()
    by_character = defaultdict(list)
    for row in rows:
        by_character[row["char_uuid"]].append(row)
    meshes = {}
    for path in sorted(args.test_shards.glob("test_chars_*.pkl")):
        with path.open("rb") as stream:
            meshes.update((mesh["uuid"], mesh) for mesh in pickle.load(stream))
    if not meshes:
        raise ValueError("No trusted MotionRig v1 test shards found")
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    skipped = []
    for character, clips in sorted(by_character.items()):
        eval_clip = next((r for r in clips if r["task_type"] == "video_to_rig_anim"), None)
        if eval_clip is None:
            continue
        fit_clip = next(
            (
                r
                for r in clips
                if r["task_type"] in {"text_to_rig_anim", "visual_refine"}
                and r["source_motion"] != eval_clip["source_motion"]
            ),
            None,
        )
        if fit_clip is None:
            skipped.append({"character": character, "reason": "No distinct calibration clip"})
            continue
        mesh = meshes[character]
        vertices, faces = mesh["vertices"], mesh["faces"]
        prediction, rotations, translations, target = _clip(eval_clip, mesh)
        _, fit_r, fit_t, fit_target = _clip(fit_clip, mesh)
        support, initial = compute_proximity_skinning_weights(vertices, mesh["joints"], mesh["parents"])
        # Use every third calibration frame to limit memory on full-resolution meshes.
        fitted = fit_skin_weights(vertices, support, initial, fit_r[::3], fit_t[::3], fit_target[::3])
        sequences = [
            np.stack(
                [skin_vertices_lbs(vertices, support, w, r, t) for r, t in zip(rotations, translations, strict=True)]
            )
            for w in (initial, fitted)
        ]
        results.append(
            {
                "character": character,
                "calibration_clip": fit_clip["source_motion"],
                "evaluation_clip": eval_clip["source_motion"],
                "baseline": _metrics(vertices, faces, target, sequences[0]),
                "fitted": _metrics(vertices, faces, target, sequences[1]),
                "reference": _metrics(vertices, faces, target, target),
            }
        )
        if args.stress_pivots:
            results[-1]["pivot_stress_test"] = _stress_test_pivots(
                mesh,
                fit_r[::3],
                fit_t[::3],
                rotations,
                translations,
                seed=42,
            )
        if len(results) <= args.visuals or character in args.visual_character:
            stem = args.output / f"example-{len(results):02d}"
            _render_comparison([*sequences, target], faces, stem.with_suffix(".gif"), eval_clip["caption"])
            for name, weights in (("rest", initial), ("fitted", fitted)):
                export_prediction_to_glb(
                    vertices,
                    faces,
                    prediction,
                    stem.with_name(f"{stem.name}-{name}.glb"),
                    skin=(support, weights),
                    apply_rigid_ik=False,
                )
        logger.info(
            "%s %.5f -> %.5f",
            character,
            results[-1]["baseline"]["surface_mean_height_share"],
            results[-1]["fitted"]["surface_mean_height_share"],
        )
    if not results:
        raise ValueError("No characters have separate calibration and evaluation clips")
    aggregate = {
        method: {metric: float(np.mean([r[method][metric] for r in results])) for metric in results[0][method]}
        for method in ("baseline", "fitted", "reference")
    }
    summary = {"count": len(results), "aggregate": aggregate, "results": results, "skipped": skipped}
    if args.stress_pivots:
        summary["pivot_stress_test"] = {
            method: {
                metric: float(np.mean([r["pivot_stress_test"][method][metric] for r in results])) for metric in totals
            }
            for method, totals in results[0]["pivot_stress_test"].items()
        }
    (args.output / "skinning-comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("%s", json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
