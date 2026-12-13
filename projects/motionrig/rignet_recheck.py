"""Reproduce saved PIS rows, then evaluate additional measures on unchanged weights."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from core.ar_gs_fragility import edges_from_faces

from .rig_stress import evaluate_sweep
from .rignet_data import examples
from .rignet_report import read_complete
from .rignet_study import CONFIG, METHODS, sha, tensors, upstream

logger = logging.getLogger(__name__)


@torch.no_grad()
def edge_audit(uid, data, weights, device):
    """Diagnostic only. Count exact rest coincidences and quantify the effect of including them."""
    v, f, j, p = (data[k].to(device) for k in ("verts", "faces", "joints", "parents"))
    a, b = edges_from_faces(f).T
    length = (v[a] - v[b]).norm(dim=-1)
    valid = length > 1e-7 * (v.amax(0) - v.amin(0)).norm()
    rotations = upstream.sample_local_rotations(
        CONFIG.n_eval_poses, len(j), CONFIG.max_angle, upstream.stable_seed(uid, CONFIG.eval_seed), device,
    )
    result = {"edges": len(a), "short_edges": int((~valid).sum()), "zero_edges": int((length == 0).sum())}
    for arm, skin in weights.items():
        y = upstream.lbs_forward(v, torch.as_tensor(skin, device=device), j, p, rotations)
        posed = (y[:, a] - y[:, b]).norm(dim=-1)
        strain = (posed / length.clamp_min(1e-8) - 1).abs()
        result[arm] = {
            "valid": float((posed[:, valid] / length[valid] - 1).abs().mean(1).mean()),
            "all_clamped": float(strain.mean(1).mean()),
            "all_clamped_p95": float(torch.quantile(strain, .95, dim=1).mean()),
        }
    return result


def recheck(source, folder, output, device):
    rows = read_complete(folder / "scores/rows.jsonl", folder / "frozen/index.jsonl")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "audit.jsonl").open("x") as out:
        for i, (item, row) in enumerate(zip(examples(source, "test"), rows, strict=True), 1):
            uid, digest, raw = item
            recorded = row["source"]
            file = folder / "frozen" / (uid + ".npz")
            if uid != row["model"] or recorded["asset"] != digest or recorded["fitted"] != sha(file):
                raise ValueError("Inconsistent input or fitted weights")
            data = tensors(raw)
            result, baseline = upstream.evaluate_model(uid, data, device, CONFIG)
            for group in ("surface_initial", "surface_final", "motion"):
                for key, value in result[group].items():
                    np.testing.assert_allclose(value, row["pis"][group][key], atol=1e-6, rtol=1e-4)
            with np.load(file) as frozen:
                weights = {name: frozen[name] for name in METHODS}
            weights.update(pis=baseline.detach().cpu().numpy(), artist=data["weights"].numpy())
            audit = edge_audit(uid, data, weights, device)
            for name, key in (("artist", "surface_initial"), ("pis", "surface_final")):
                np.testing.assert_allclose(audit[name]["valid"], result[key]["edge_strain_mean"], rtol=1e-5, atol=1e-7)
            stress = evaluate_sweep(uid, raw, weights)
            saved = output / (uid + ".npz")
            np.savez_compressed(saved, **{k: raw[k] for k in ("vertices", "joints", "parents", "faces")}, **weights)
            record = {"model": uid, "asset": digest, "weights": sha(saved), "edges": audit, "sweep": stress}
            out.write(json.dumps(record, allow_nan=False) + "\n")
            out.flush()
            logger.info("Rechecked %d / %s", i, uid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    recheck(args.source, args.folder, args.output, torch.device(args.device))
