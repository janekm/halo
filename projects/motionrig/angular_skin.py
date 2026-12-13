"""Optimize all infinitesimal rotational probes of a linear blend skin at once."""

from __future__ import annotations

import torch


def hierarchy(parents):
    """D[i,j] is 1 when joint i belongs to the subtree at j, excluding root rotation."""
    ids = parents.detach().cpu().tolist()
    if not ids or ids[0] != -1 or any(k < 0 or k >= j for j, k in enumerate(ids[1:], 1)):
        raise ValueError("Expected one topologically ordered tree")
    rows = torch.eye(len(ids))
    rows[0] = 0
    for i, parent in enumerate(ids[1:], 1):
        rows[i] += rows[parent]
    return rows.to(parents.device)


def response(vertices, joints, edges):
    """Squared axial edge-strain coefficients per unit isotropic local rotation.

    Let c_ij be vertex i's total weight below joint j. Its first-order movement
    due to local angular velocity w_j is c_ij * (w_j cross (x_i - p_j)).
    The common part of the two endpoints' responses is a rigid rotation.
    Its projection onto the edge cancels. Only the difference of c remains.
    """
    s, t = edges.T
    x = vertices[s]
    edge = vertices[t] - x
    sq = edge.square().sum(-1, keepdim=True)
    lever = torch.linalg.cross(x[:, None] - joints, edge[:, None], dim=-1)
    return lever.square().sum(-1) / sq.square()


def refine(vertices, faces, joints, parents, initial, *, steps=180, tether=12., radius=.025, geometry=True, balance=False):
    """Minimize expected axial strain with a bound on change in trajectory.

    Each vertex has at most four active influences, including the original
    ones when compatible with the cap. The trust bound is on *linearized*
    motion relative to that four-weight starting skin. Finite rotations
    must be checked separately.
    """
    graph = hierarchy(parents).to(vertices)
    if (
        steps < 1 or tether < 0 or radius <= 0 or len(vertices) != len(initial)
        or initial.shape[1] != len(parents) or len(joints) != len(parents)
        or not torch.isfinite(initial).all() or (initial < 0).any()
        or (initial.sum(1) <= 0).any() or not len(faces)
    ):
        raise ValueError("Expected a finite skin and positive iteration budget")
    diag = (vertices.amax(0) - vertices.amin(0)).norm()
    if not diag > 0:
        raise ValueError("Zero extent")
    edges = faces[:, [[0, 1], [0, 2], [1, 2]]].reshape(-1, 2).sort(dim=1).values
    # Sort a single integer key, then recover both endpoints.
    code, edge_ids = (edges[:, 0].long() * len(vertices) + edges[:, 1]).unique(return_inverse=True)
    s, t = code // len(vertices), code % len(vertices)
    take = (vertices[s] - vertices[t]).norm(dim=1) > 1e-7 * diag
    s, t = s[take], t[take]
    if not len(s):
        raise ValueError("No valid edges")
    coefficient = response(vertices, joints, torch.stack([s, t], 1))
    if balance:
        # Mix uniform and incident-area measures. Each integrates to one.
        a, b, c = vertices[faces].unbind(1)
        area = torch.linalg.cross(b - a, c - a, dim=-1).norm(dim=-1)
        mass = vertices.new_zeros(len(code)).index_add_(0, edge_ids, area.repeat_interleave(3))[take]
        # Fused products can leave residuals even for repeated face corners.
        if not area.max() > torch.finfo(area.dtype).eps * diag.square() or not mass.sum() > 0:
            raise ValueError("No positive-area edges")
        factor = .5 + .5 * mass / mass.mean()
        # After removing common rotation, the difference of endpoint
        # velocities depends on the full lever at the edge midpoint. Axial
        # strain alone under-penalizes motion transverse to a long edge.
        middle = .5 * (vertices[s] + vertices[t])
        distance2 = (middle[:, None] - joints).square().sum(2)
        coefficient += .5 * distance2 / (vertices[s] - vertices[t]).square().sum(1, keepdim=True)
        # Coincident vertices may be seams or different moving components.
        # Preserve their original compact distributions in either case.
        _, ids, counts = torch.unique(vertices, dim=0, return_inverse=True, return_counts=True)
        fixed = counts[ids] > 1
    if not geometry:
        coefficient = torch.ones_like(coefficient)
    initial = initial / initial.sum(1, keepdim=True)
    neighbor = torch.zeros_like(initial)
    neighbor.index_add_(0, s, initial[t])
    neighbor.index_add_(0, t, initial[s])
    neighbor /= neighbor.sum(1, keepdim=True).clamp_min(1)
    priority = (initial > 0).to(initial) * (2 + initial) + neighbor * (initial == 0)
    slots = priority.topk(min(4, len(joints)), dim=1).indices
    old = initial.gather(1, slots)
    old = old / old.sum(1, keepdim=True)
    support = neighbor.gather(1, slots)
    keep = (old + support) > 0
    scores = (old + .06 * support).clamp_min(1e-8).log().detach().requires_grad_()
    zeros = torch.zeros_like(initial)
    reference = zeros.scatter(1, slots, old)
    bind = reference @ graph
    distance = (vertices[:, None] - joints).square().sum(-1)
    scale = (bind.square() * distance).sum().clamp_min(1e-12)
    optimizer = torch.optim.Adam([scores], lr=.097)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    strength = vertices.new_tensor(tether)
    for _ in range(steps):
        w = scores.masked_fill(~keep, -torch.inf).softmax(1)
        if balance:
            w = torch.where(fixed[:, None], old, w)
        cumulative = zeros.scatter(1, slots, w) @ graph
        energy = ((cumulative[s] - cumulative[t]).square() * coefficient).sum(1)
        # A smooth norm limits outliers on tiny mesh features.
        fidelity = ((cumulative - bind).square() * distance).sum() / scale
        strain = (energy + .035**2).sqrt()
        if balance:
            strain = strain * factor
        loss = strain.mean() + strength * fidelity
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if balance:
            # Adjust the fidelity multiplier in log space. The hard final
            # projection still enforces the original linearized motion bound.
            feedback = fidelity.detach().sqrt() / radius - .98
            strength = strength * torch.exp((.09 * feedback).clamp(-.12, .15))
    with torch.no_grad():
        candidate = zeros.scatter(1, slots, scores.masked_fill(~keep, -torch.inf).softmax(1))
        if balance:
            candidate = torch.where(fixed[:, None], reference, candidate)
        ratio = (((candidate @ graph - bind).square() * distance).sum() / scale).sqrt()
        fraction = (radius / ratio.clamp_min(1e-12)).clamp_max(1.)
        result = torch.lerp(reference, candidate, fraction)
        if not torch.isfinite(result).all():
            raise ValueError("Nonfinite probe fit")
    return result
