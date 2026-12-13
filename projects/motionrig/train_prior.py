"""Train auxiliary mesh-only corrections from the isolated supervision journals."""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as F

from .rig_prior import RigPrior
from .rig_targets import training_split
from .rignet_topology import digest

logger = logging.getLogger(__name__)
INPUTS = ("node", "relation", "vertex", "influences", "allowed", "base")


def read_targets(folder, index):
    train = training_split(index)
    records = {}
    for path in sorted(folder.rglob("records.jsonl")):
        for line in path.read_text().splitlines():
            item = json.loads(line)
            uid = item["model"]
            if uid in records or uid not in train or item["asset"] != train[uid]["asset"]:
                raise ValueError("Unregistered, repeated or mismatched training target")
            records[uid] = (path.parent / (uid + ".npz"), item)
    if set(records) != set(train):
        raise ValueError("Incomplete training results")
    for uid, (file, row) in sorted(records.items()):
        if "failure" in row:
            continue
        if row["target"] != digest(file):
            raise ValueError(f"Changed supervision for {uid}")
        with np.load(file, allow_pickle=False) as data:
            yield {k: data[k] for k in data.files}


def pack(examples, device):
    """Use padding only along the joint axis, and mask it in both loss and normalization."""
    limit = max(len(r["node"]) for r in examples)
    arrays = {}
    for row in examples:
        n = len(row["node"])
        for key, data in row.items():
            if key == "polar":
                continue
            if key == "node":
                data = np.column_stack([data, row["polar"]])
            if key in ("vertex", "influences", "base", "allowed", "static_weight", "motion_weight"):
                data = np.pad(data, [(0, 0), (0, 4 - data.shape[1])] + [(0, 0)] * (data.ndim - 2))
            if key == "relation":
                data = np.pad(data, [(0, 0), (0, limit - n), (0, limit - n)])
            if key in ("node", "root", "motion_delta", "motion_keep", "static_delta", "static_keep"):
                data = np.pad(data, [(0, limit - n)] + [(0, 0)] * (data.ndim - 1))
            arrays.setdefault(key, []).append(data)
        arrays.setdefault("mask", []).append(np.arange(limit) < n)
    return {k: torch.from_numpy(np.stack(v)).to(device) for k, v in arrays.items()}


def batch(data, ids, count):
    sample = torch.randint(data["vertex"].shape[1], (len(ids), count), device=ids.device)
    width = int(data["mask"][ids].sum(1).max())
    result = {}
    for k, v in data.items():
        if k in ("vertex", "influences", "allowed", "base", "motion_weight", "static_weight"):
            result[k] = v[ids[:, None], sample]
        elif k == "relation":
            result[k] = v[ids, :, :width, :width]
        else:
            result[k] = v[ids, :width]
    return result


def training_loss(estimates, inputs, label):
    shift, logit, weights = estimates
    keep = inputs[label + "_keep"]
    target = inputs[label + "_weight"]
    delta = inputs[label + "_delta"]
    # A removed joint has no pivot loss. A root can move but can never be dropped.
    valid = inputs["mask"] & ~inputs["root"]
    flag = F.binary_cross_entropy_with_logits(logit, keep.float(), reduction="none")
    flag = (flag * valid).sum(1) / valid.sum(1).clamp_min(1)
    live = inputs["mask"] & keep
    cost = F.smooth_l1_loss(shift / .02, delta / .02, beta=.5, reduction="none").sum(2)
    position = (cost * live).sum(1) / live.sum(1).clamp_min(1)
    # The Brier score keeps rare high-weight changes from dominating.
    attachment = (weights - target).square().sum(-1).mean(1)
    return torch.stack([flag, position, attachment], dim=-1).mean(0)


def train(data, settings, fraction, seed):
    if not 0 <= fraction <= 1:
        raise ValueError("Expected a motion fraction between zero and one")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    node = data["node"]
    device = node.device
    model = RigPrior(**settings["network"]).to(device)
    x = node[data["mask"]]
    model.center.copy_(x.mean(0))
    model.spread.copy_(x.std(0, correction=0).clamp_min(.003))
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, settings["epochs"], eta_min=.00004)
    scale = x.new_tensor([1., .9, 4.])
    history = []
    for epoch in range(settings["epochs"]):
        total = torch.zeros(3, device=device)
        for ids in torch.randperm(len(node), device=device).split(settings["batch_size"]):
            inputs = batch(data, ids, settings["vertices_per_batch_item"])
            out = model(*(inputs[k] for k in INPUTS))
            components = training_loss(out, inputs, "static") * (1 - fraction)
            components += training_loss(out, inputs, "motion") * fraction
            optimizer.zero_grad(set_to_none=True)
            (scale @ components).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
            total += components.detach() * len(ids)
        scheduler.step()
        metrics = (total / len(node)).tolist()
        if not np.isfinite(metrics).all():
            raise ValueError("Nonfinite training loss")
        history.append(metrics)
        if epoch % 8 == 0 or epoch + 1 == settings["epochs"]:
            logger.info("Epoch %d seed %s fraction %g, losses %s", epoch + 1, seed, fraction, np.round(metrics, 5))
    return model.eval(), history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("rig_prior.yaml"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = yaml.safe_load(args.config.read_text())
    args.output.mkdir(parents=True)
    data = pack(list(read_targets(args.inputs, args.index)), args.device)
    with (args.output / "training.jsonl").open("x") as log:
        for seed in config["seeds"]:
            for label, fraction in config["motion_fractions"].items():
                model, history = train(data, config, fraction, seed)
                file = args.output / f"{label}-{seed}.npz"
                model.save(file)
                row = {
                    "name": label, "seed": seed, "checkpoint": digest(file), "file": file.name,
                    "training_cases": len(data["node"]), "config": digest(args.config), "loss": history,
                }
                print(json.dumps(row, allow_nan=False), file=log, flush=True)


if __name__ == "__main__":
    main()
