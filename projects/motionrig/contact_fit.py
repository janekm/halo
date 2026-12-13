"""Space-time contact fitting in centroidal coordinates.

This stage uses a specified event schedule, a floor at Z=0 and SI units. It
optimizes absolute link rotations and centroid translations together. The
skinned sole is allowed to roll, so the contact point is not a fixed ankle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.interpolate import CubicSpline
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation


def _blocks(x):
    frames, height, width = x.shape
    b = sparse.bsr_matrix((x, np.arange(frames), np.arange(frames + 1)), shape=(frames * height, frames * width))
    y = b.tocsr()
    y.eliminate_zeros()
    return y


def _lift(d, size=3):
    return sparse.kron(d, sparse.eye(size), format="csr")


def derivative(t):
    dt = np.diff(t)
    if len(dt) < 1 or not np.isfinite(dt).all() or np.any(dt <= 0):
        raise ValueError("Need increasing timestamps")
    return sparse.diags([-1 / dt, 1 / dt], [0, 1], shape=(len(dt), len(t)), format="csr")


def differentials(t):
    velocity = derivative(t)
    accel = derivative((t[1:] + t[:-1]) * .5) @ velocity
    return velocity, accel


def _cross(value):
    """Jacobian of a point under a left-multiplicative rotation."""
    out = np.zeros((*value.shape[:-1], 3, 3))
    out[..., 0, 1] = value[..., 2]
    out[..., 0, 2] = -value[..., 1]
    out[..., 1, 0] = -value[..., 2]
    out[..., 1, 2] = value[..., 0]
    out[..., 2, 0] = value[..., 1]
    out[..., 2, 1] = -value[..., 0]
    return out.swapaxes(1, 2).reshape(len(value), 3, -1)


def _rotvec(matrix):
    return Rotation.from_matrix(matrix.reshape(-1, 3, 3)).as_rotvec().reshape(*matrix.shape[:-2], 3)


def _rotation(value):
    return Rotation.from_rotvec(value.reshape(-1, 3)).as_matrix().reshape(*value.shape, 3)


class WeightedSystem:
    def __init__(self):
        self.blocks = []
        self.targets = []

    def add(self, jac, residual, weight):
        signal = np.asarray(residual)
        w = np.broadcast_to(weight, signal.shape).ravel()
        active = np.flatnonzero(w)
        if not len(active):
            return
        self.blocks.append(jac[active].multiply(w[active, None]))
        self.targets.append(signal.ravel()[active] * w[active])

    def step(self):
        a = sparse.vstack(self.blocks, format="csr")
        target = np.concatenate(self.targets)
        # Each residual touches only a few adjacent frames. Time-major column
        # order keeps the solve bandwidth small without a graph reorder.
        normal = (a.T @ a).tocsc()
        x = spsolve(normal, -(a.T @ target), permc_spec="NATURAL")
        if not np.isfinite(x).all():
            raise ValueError("Unconstrained or non-finite pose update")
        return x


@dataclass(frozen=True)
class Sole:
    basis: np.ndarray

    @classmethod
    def from_skin(cls, vertices, pivots, indices, weights, ids):
        data = np.zeros((len(ids), len(pivots), 4))
        if not len(ids):
            raise ValueError("An empty sole is not a valid support")
        i = np.arange(len(ids))
        for j, w in zip(indices[ids].T, weights[ids].T, strict=True):
            data[i, j, :3] += w[:, None] * (vertices[ids] - pivots[j])
            data[i, j, 3] += w
        return cls(data.reshape(len(ids), -1))

    def sample(self, state):
        return (state.transforms @ self.basis.T).transpose(0, 2, 1)

    def patch(self, height, temperature):
        below = height - np.min(height, axis=1, keepdims=True)
        w = np.exp(-below / temperature)
        return ((w / w.sum(axis=1, keepdims=True)) @ self.basis).reshape(len(height), -1, 4)


@dataclass(frozen=True)
class Linearization:
    joints: np.ndarray
    contributions: np.ndarray
    transforms: np.ndarray
    rotations: np.ndarray
    membership: np.ndarray
    centroid: np.ndarray
    momentum: np.ndarray
    angular: np.ndarray
    root: np.ndarray

    def measure(self, patch, frames):
        """Derivative of a skinned patch at fixed barycentric mass."""
        w = patch[:, :, 3]
        own = np.einsum("tjik,tjk->tji", self.rotations[frames], patch[:, :, :3])
        points = own.sum(axis=1) + np.einsum("tj,tjk->tk", w, self.joints[frames])
        groups = np.einsum("tj,tjgk->tgk", w, self.contributions[frames])
        groups += np.einsum("tji,jg->tgi", own, self.membership)
        eye = np.broadcast_to(np.eye(3), (len(w), 3, 3))
        return points, np.concatenate([eye, _cross(groups)], axis=-1)


def linearize(model, pivots, groups, rotations, offsets, centroid, times):
    """Joint motions are sums of rotated rest links, with the centroid fixed."""
    p = model.parents
    count = len(times)
    slots = np.eye(max(groups) + 1)[groups]
    q, momentum, angular = model.momentum_operator(rotations, offsets, centroid, times, groups)
    root = 2 * centroid - q
    link = np.zeros((count, len(p), slots.shape[1], 3))
    for j, parent in enumerate(p[1:], 1):
        link[:, j] = link[:, parent]
        r = offsets[:, j] + (pivots[j] - pivots[parent])
        link[:, j, groups[parent]] += np.einsum("tij,tj->ti", rotations[:, parent], r)
    joints = root[:, None] + link.sum(axis=2)
    body = model.body
    offsets_world = np.einsum("tjik,jk->tji", rotations, body.offset)
    weight = body.mass / body.mass.sum()
    centre = np.einsum("tjgi,j->tgi", link, weight) + np.einsum("tji,jg,j->tgi", offsets_world, slots, weight)
    link -= centre[:, None]
    transforms = np.concatenate([rotations, joints[..., None]], axis=-1).swapaxes(1, 2)
    return Linearization(joints, link, transforms.reshape(count, 3, -1), rotations, slots, centroid, momentum, angular, root)


@dataclass(frozen=True)
class Schedule:
    times: np.ndarray
    stance: np.ndarray
    clearance: np.ndarray
    flights: tuple
    rotation_scale: np.ndarray
    scale: float = 1.
    friction: float = .95
    slip_speed: float | None = None

    def airborne(self):
        air = np.zeros(len(self.times), dtype=bool)
        for start, end in self.flights:
            if not 0 < start < end - 1 < end < len(air) - 1 or air[start:end + 1].any():
                raise ValueError("Invalid or overlapping flight")
            air[start + 1:end] = True
        if np.any(air == self.stance.any(axis=1)):
            raise ValueError("Every grounded frame needs support and every flight needs clearance")
        return air


def _support(sole, state, cfg, leg, system, strength):
    planted = cfg.stance[:, leg]
    xyz = sole.sample(state)
    z = xyz[:, :, 2]
    low = z.min(axis=1)
    h = cfg.scale
    patch = sole.patch(z, .0006 * h)
    _, jac = state.measure(patch, slice(None))
    desired = cfg.clearance[:, leg]
    weight = np.where(planted, 1. / .00055, np.where(low < desired, 1. / .0013, 0.))
    system.add(_blocks(jac[:, 2:3]), low - desired, weight * strength / h)

    # Penalize the motion of the *same* material elements, weighted near
    # the floor at both endpoints. A moving heel can roll over the toes.
    both = planted[1:] & planted[:-1]
    common = sole.patch(.5 * (z[1:] + z[:-1]), .003 * h)
    left, jl = state.measure(common, slice(None, -1))
    right, jr = state.measure(common, slice(1, None))
    width = jac.shape[-1]
    pad = sparse.csr_matrix((2 * len(left), width))
    tangent = sparse.hstack([pad, _blocks(jr[:, :2])]) - sparse.hstack([_blocks(jl[:, :2]), pad])
    # A fixed interval penalty weakens at high frame rates. A speed prior
    # uses local time steps, including nonuniform landing intervals.
    distance = .0012 * h if cfg.slip_speed is None else cfg.slip_speed * np.diff(cfg.times)[:, None]
    system.add(tangent.tocsr(), (right - left)[:, :2], both[:, None] * strength / distance)

    # Bounding box of near-contact skin for the pressure test.
    active = z < low[:, None] + .012 * h
    lo = np.where(active[:, :, None], xyz[:, :, :2], np.inf).min(axis=1)
    hi = np.where(active[:, :, None], xyz[:, :, :2], -np.inf).max(axis=1)
    lo[~planted] = np.inf
    hi[~planted] = -np.inf
    return lo, hi


def _dynamics(system, state, cfg, patches, gravity, air, centroid_jac, angles_jac, strength):
    t, centre = cfg.times, state.centroid
    v, a = differentials(t)
    h = cfg.scale
    acceleration = a @ centre - gravity
    free = air[1:-1]
    jac = _lift(a) @ centroid_jac
    # Zero external force in flight. Permit a positive vertical reaction on
    # the floor and penalize horizontal forces outside a friction cone.
    system.add(jac, acceleration, free[:, None] * strength / .075)
    # Release smoothly. The final stance sample covers only half a step
    # of contact, with the centre already accelerating downwards.
    ends = np.flatnonzero(np.diff(np.r_[False, free].astype(int)) > 0) - 1
    system.add(jac[np.ravel(3 * ends[:, None] + np.arange(3))],
               acceleration[ends], strength / 2.35)
    ground = ~free
    g = acceleration[:, 2]
    horizontal = np.linalg.norm(acceleration[:, :2], axis=1)
    margin = horizontal - cfg.friction * g
    gradient = np.column_stack([
        acceleration[:, :2] / np.maximum(horizontal[:, None], .1),
        -cfg.friction * np.ones_like(g),
    ])
    system.add(_blocks(gradient[:, None]) @ jac, margin, (ground & (margin > 0)) * strength / .18)
    system.add(jac[2::3], g, (ground & (g < 0)) * strength / .08)
    limit = np.where(free, np.inf, 10.5)
    normal = gradient.copy()
    normal[:, 2] = 0.
    system.add(_blocks(normal[:, None]) @ jac, horizontal - 10.5, (horizontal > limit) * strength / 1.1)
    system.add(jac[2::3], g - 56., (ground & (g > 56.)) * strength / 1.2)
    # Explicit velocity is measured by MuJoCo in generalized coordinates.
    diff = derivative((t[1:] + t[:-1]) * .5)
    momentum = diff @ state.momentum
    operator = (state.angular[:-1] + state.angular[1:]) * .5
    jh = _lift(diff) @ _blocks(operator) @ _lift(v, operator.shape[2]) @ angles_jac
    system.add(jh, momentum, free[:, None] * strength / (.34 * h))

    # Vertical ground force times the centre of pressure, resolved from
    # COM torque. Axis-aligned bounds are a relaxation of the support hull.
    lower = np.min([x[0] for x in patches], axis=0)[1:-1].copy()
    upper = np.max([x[1] for x in patches], axis=0)[1:-1].copy()
    lower[free] = upper[free] = 0
    mid = centre[1:-1]
    spin = np.array([[0., -1., 0.], [1., 0., 0.]])
    moment = momentum @ spin.T + mid[:, :2] * g[:, None] - mid[:, 2:] * acceleration[:, :2]
    cross = np.zeros((len(g), 2, 3))
    cross[:, 0, 0] = cross[:, 1, 1] = g
    cross[:, :, 2] = -acceleration[:, :2]
    jbase = _blocks(cross) @ centroid_jac[3:-3] + sparse.kron(sparse.eye(len(g)), spin, format="csr") @ jh
    for direction, edge in ((1, upper), (-1, lower)):
        cross[:, 0, 0] = cross[:, 1, 1] = -mid[:, 2]
        cross[:, :, 2] = mid[:, :2] - edge
        residual = moment - edge * g[:, None]
        active = (direction * residual > 0) & ground[:, None] & (g[:, None] > .3)
        system.add(jbase + _blocks(cross) @ jac, residual, active * strength / (.43 * h))


def fit_motion(model, pivots, rotations, roots, offsets, groups, soles, cfg, *, steps=14, target=None, report=None, contact_weight=1.):
    """Jointly update articulation and root trajectory, keeping offsets fixed."""
    air = cfg.airborne()
    frames, groups_count = len(roots), max(groups) + 1
    h = cfg.scale
    if len(soles) != cfg.stance.shape[1] or cfg.rotation_scale.shape != (groups_count, 3):
        raise ValueError("Pose groups or contacts do not match surface")
    if len(groups) != len(pivots) or cfg.stance.shape != cfg.clearance.shape or len(cfg.stance) != frames:
        raise ValueError("Invalid schedule")
    v, a = differentials(cfg.times)
    j = derivative(cfg.times[1:-1]) @ a
    w = 3 + groups_count * 3
    variable = sparse.eye(w, format="csr")
    jc = sparse.kron(sparse.eye(frames), variable[:3], format="csr")
    jr = sparse.kron(sparse.eye(frames), variable[3:], format="csr")
    raw = model.coordinates(rotations, roots, offsets)
    prior, _ = model.sample(raw)
    centre = prior.copy()
    if target is None:
        target = prior
    else:
        centre = target.copy()
    pose = rotations.copy()
    correction = np.tile(np.eye(3), (frames, groups_count, 1, 1))
    rv = _lift(v, w - 3) @ jr
    ra = _lift(a, w - 3) @ jr
    cv, ca, cj = (_lift(d) @ jc for d in (v, a, j))
    for it in range(steps):
        state = linearize(model, pivots, groups, pose, offsets, centre, cfg.times)
        system = WeightedSystem()
        strength = min(1., .055 * 1.50**it)
        # A fixed first pose preserves the exact rest frame.
        delta = _rotvec(correction).reshape(frames, -1)
        system.add(jr, delta, 1 / cfg.rotation_scale.ravel())
        system.add(jr[:w - 3], delta[0], 1e4)
        system.add(rv, v @ delta, .37 * np.sqrt(h))
        system.add(ra, a @ delta, .018 * h)
        system.add(jc, centre - target, np.array([26., 20., 25.]) / h)
        system.add(jc[:3], centre[0] - prior[0], 1e5 / h)
        system.add(jc[-3:], centre[-1] - prior[-1], 500 / h)
        system.add(cv, v @ (centre - target), .52 / np.sqrt(h))
        system.add(ca, a @ centre, .15)
        system.add(cj, j @ centre, .005 * np.sqrt(h))
        patches = [_support(sole, state, cfg, i, system, strength * contact_weight) for i, sole in enumerate(soles)]
        _dynamics(system, state, cfg, patches, model.gravity, air, jc, jr, strength)
        # Damping bounds each local step even when a toe loses contact.
        system.add(jr, np.zeros_like(delta), 5.)
        system.add(jc, np.zeros_like(centre), 16. / h)
        dx = system.step().reshape(frames, w)
        dx[0] = 0
        dxr = dx[:, 3:].reshape(frames, -1, 3)
        limit = max(1., np.linalg.norm(dxr, axis=2).max() / .25)
        step = min(.71, 1. / limit, .18 + (steps - 1 - it) * .108)
        if report:
            report(it, state, dx, step)
        centre += step * dx[:, :3]
        correction = _rotation(step * dxr) @ correction
        pose = correction[:, groups] @ rotations

    for start, end in cfg.flights:
        sec = cfg.times[start:end + 1]
        centre[start:end + 1] = model.ballistic(sec, centre[start], centre[end])
    solved = linearize(model, pivots, groups, pose, offsets, centre, cfg.times)
    return pose, solved.root


def densify(rotations, roots, offsets, times, parents, subdivisions=4):
    """Smooth intermediate keys on the local quaternion hemisphere.

    Subdivide the source intervals exactly. Interpolating global rotations
    independently can alter the path of the hands across a bent elbow.
    """
    if subdivisions < 1 or not isinstance(subdivisions, int):
        raise ValueError("Expected an integer number of subdivisions")
    local = rotations.copy()
    local[:, 1:] = rotations[:, parents[1:]].swapaxes(-1, -2) @ rotations[:, 1:]
    quat = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_quat().reshape(len(times), -1, 4)
    same = np.sum(quat[1:] * quat[:-1], axis=-1) >= 0
    quat[1:] *= np.cumprod(np.where(same, 1., -1.), axis=0)[:, :, None]
    at = np.linspace(0, len(times) - 1, (len(times) - 1) * subdivisions + 1)
    new = np.interp(at, np.arange(len(times)), times)
    interp = CubicSpline(times, quat, axis=0)(new)
    out = Rotation.from_quat(interp.reshape(-1, 4)).as_matrix().reshape(len(new), -1, 3, 3)
    for child, parent in enumerate(parents[1:], 1):
        out[:, child] = out[:, parent] @ out[:, child]
    # A line segment stays in the original convex bound on offset magnitude.
    left = np.minimum(at.astype(int), len(times) - 2)
    lerp = (at - left)[:, None, None]
    tracks = (1 - lerp) * offsets[left] + lerp * offsets[left + 1]
    return out, CubicSpline(times, roots, axis=0)(new), tracks, new


def reconcile(model, rotations, roots, offsets, times, flight_indices, floor):
    """Ground the full skinned surface and project each flight, in metres.

    The floor function returns the signed lowest Z per key from the actual
    skinned geometry. A clip with limbs too long for its flight is rejected.
    """
    raw = model.coordinates(rotations, roots, offsets)
    com, _ = model.sample(raw)
    z = floor(rotations, roots, offsets)
    if not np.isfinite(z).all() or not -1e-5 <= z[0] <= 1e-4:
        raise ValueError("Rest frame must start on the ground")
    z[0] = 0.
    delta = np.zeros_like(roots)
    delta[:, 2] = -z
    for start, end in flight_indices:
        span = slice(start, end + 1)
        launch, touch = com[start] + delta[start], com[end] + delta[end]
        path = model.ballistic(times[span], launch, touch)
        delta[span] = path - com[span]
    penetration = (z + delta[:, 2]).min()
    if penetration < -1e-5:
        raise ValueError(f"Airborne surface below ground by {-penetration:.6f} m")
    return roots + delta


def conserve_spin(model, rotations, roots, offsets, times, flights, *, iterations=12, tolerance=1.e-6):
    """Enforce constant angular momentum about the free-flight centroid.

    Project the motion onto a common angular momentum for each flight, using
    MuJoCo's locked inertia as the derivative under a whole-body rotation.
    The integrated correction is zero at both boundaries. This preserves
    relative joint angles, prescribed takeoff and landing, and the COM path.
    """
    pose, root = rotations.copy(), roots.copy()
    groups = np.zeros(len(model.parents), dtype=int)
    for start, end in flights:
        sl = slice(start, end + 1)
        t = times[sl]
        dt = np.diff(t)
        if len(dt) < 2 or np.any(dt <= 0):
            raise ValueError("Invalid rotation interval")
        target = None
        for iteration in range(iterations + 1):
            centroid, momentum, inertia = model.momentum_operator(pose[sl], offsets[sl], root[sl], t, groups)
            if target is None:
                target = centroid
            root[sl] += target - centroid
            # Solve for one world momentum such that the integrated
            # incremental angular velocity returns to zero displacement.
            inv = np.linalg.inv(.5 * (inertia[:-1] + inertia[1:])) * dt[:, None, None]
            drift = np.einsum("tij,tj->ti", inv, momentum)
            common = np.linalg.solve(inv.sum(axis=0), drift.sum(axis=0))
            if np.max(np.linalg.norm(momentum - common, axis=1)) < tolerance:
                break
            if iteration == iterations:
                raise ValueError("Angular momentum projection did not converge")
            change = np.cumsum(inv @ common - drift, axis=0)[:-1]
            interior = slice(start + 1, end)
            pose[interior] = _rotation(change)[:, None] @ pose[interior]
    return pose, root
