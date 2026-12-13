"""A mesh-only update to a proposed rig, trained using motion or static supervision.

The small network shares parameters across all joints and all candidate skin
influences. Each message-passing layer sees parent, child and skin-adjacent
nodes. Inference has no access to the subject's poses or artist skeleton.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .motion_branches import collapse
from .rig_features import Features


class Exchange(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.mix = nn.Sequential(nn.Linear(4 * width, width), nn.SiLU(), nn.Dropout(dropout), nn.Linear(width, width))

    def forward(self, x, relation):
        h = self.norm(x)
        pooled = relation @ h[:, None]
        return x + self.mix(torch.cat([h, *pooled.unbind(1)], -1))


class RigPrior(nn.Module):
    """Joint placement, branch survival and local skin probabilities."""

    def __init__(self, width=96, layers=2, dropout=.1):
        super().__init__()
        self.settings = {"width": width, "layers": layers, "dropout": dropout}
        self.register_buffer("center", torch.zeros(65))
        self.register_buffer("spread", torch.ones(65))
        self.embed = nn.Sequential(nn.Linear(65, width), nn.SiLU(), nn.Linear(width, width))
        self.stack = nn.ModuleList(Exchange(width, dropout) for _ in range(layers))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 12))
        self.paint = nn.Sequential(nn.Linear(26, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU(), nn.Linear(24, 1))

    def forward(self, node, relation, vertex, influences, allowed, base):
        h = self.embed(((node - self.center) / self.spread).clamp(-5, 5))
        for layer in self.stack:
            h = layer(h, relation)
        output = self.out(h)
        context = output[:, :, 4:][torch.arange(len(node), device=node.device)[:, None, None], influences]
        logit = self.paint(torch.cat([context, vertex], dim=-1))[..., 0]
        # A residual on log probabilities can activate a zero slot only if it
        # has support on the one-ring. Existing weights remain the reference.
        prior = (base + .05 * vertex[..., 3]).clamp_min(1.e-7).log()
        weight = (logit + prior).masked_fill(~allowed, -torch.inf).softmax(-1)
        return .06 * torch.tanh(output[..., :3]), output[..., 3], weight

    def save(self, path: Path):
        state = {k: v.detach().cpu().numpy() for k, v in self.state_dict().items()}
        np.savez_compressed(path, settings=json.dumps(self.settings), **state)

    @classmethod
    def read(cls, path: Path):
        """Load plain tensor arrays, with no pickle or executable deserialization."""
        with np.load(path, allow_pickle=False) as state:
            model = cls(**json.loads(str(state["settings"])))
            model.load_state_dict({k: torch.tensor(state[k]) for k in state.files if k != "settings"})
        return model.eval()


@dataclass(frozen=True)
class Update:
    shifts: np.ndarray
    keep: np.ndarray
    weights: np.ndarray


@torch.no_grad()
def predict(models, fields: Features):
    """Ensemble in probability space on a common hypothesis and support."""
    if not models:
        raise ValueError("Missing correction networks")
    inputs = [
        torch.as_tensor(x)[None] for x in (
            np.column_stack([fields.node, fields.polar]), fields.relation, fields.vertex,
            fields.influences, fields.allowed, fields.base,
        )
    ]
    updates = [net.eval()(*inputs) for net in models]
    delta, logits, weights = (torch.cat(out) for out in zip(*updates, strict=True))
    return Update(
        delta.mean(0).numpy() * fields.direction, logits.sigmoid().mean(0).numpy(), weights.mean(0).numpy(),
    )


def apply(vertices, parents, skin, fields: Features, update: Update, *, threshold, shift, paint):
    """Apply the bounded update and merge redundant weights through the hierarchy."""
    if not all(0 <= v <= 1 for v in (threshold, shift, paint)) or not np.isfinite(update.shifts).all():
        raise ValueError("Nonfinite correction or invalid strength")
    if (threshold, shift, paint) == (0, 0, 0):
        return parents, skin
    weights = (1. - paint) * fields.base + paint * update.weights
    if (
        not np.isfinite(update.keep).all() or not np.isfinite(weights).all()
        or (weights < 0).any() or not np.allclose(weights.sum(1), 1., atol=1.e-5)
    ):
        raise ValueError("Invalid skin or confidence")
    scale = np.ptp(vertices, axis=0).max()
    delta = shift * scale * update.shifts.astype(float)
    length = np.linalg.norm(skin.pivots - skin.pivots[parents], axis=1)
    limit = np.where(parents >= 0, np.clip(.5 * length, .008 * scale, .06 * scale), .04 * scale)
    delta *= np.minimum(1., limit / np.maximum(np.linalg.norm(delta, axis=1), 1.e-12))[:, None]
    adjusted = replace(skin, pivots=skin.pivots + delta)
    if paint:
        adjusted = replace(adjusted, indices=fields.influences[fields.remap], weights=weights[fields.remap])
    keep = (update.keep >= threshold) | (parents < 0)
    return (parents, adjusted) if keep.all() else collapse(parents, adjusted, keep)
