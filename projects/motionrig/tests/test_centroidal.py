"""Test MuJoCo mass properties, the inverse fit and metric playback on independent geometry."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from projects.motionrig.contact_fit import Schedule, Sole, conserve_spin, linearize
from projects.motionrig.elastic import elastic_surface
from projects.motionrig.export_glb import export_prediction_to_glb
from projects.motionrig.replay_glb import replay
from projects.motionrig.schema import REST_HEIGHT, RigJoint, RigMotionPrediction
from projects.motionrig.video_fit import Animation

pytest.importorskip("mujoco")
from projects.motionrig.centroidal import CentroidalModel, inertials  # noqa: E402
from projects.motionrig.physics import project_motion, refine_schedule  # noqa: E402


def box(n=19):
    # Parent order is intentionally different from MuJoCo's depth-first order.
    v = np.array(list(product([-.15, .15], [-.3, .3], [0., 1.])))
    f = ConvexHull(v).simplices
    p = np.array([-1, 0, 0, 1])
    j = np.array([[0, 0, .42], [0, -.08, .6], [0, .12, .55], [.06, -.2, .8]])
    idx = np.array([[0, i] for i in [1, 3, 2, 2, 1, 3, 1, 2]])
    w = np.tile([.24, .76], (len(v), 1))
    a = Animation(j, idx, w, np.tile(np.eye(3), (n, 4, 1, 1)), np.tile(j[0], (n, 1)))
    return v, f, p, a


def test_mass_coordinates_and_world_angular_operator():
    v, f, parents, anim = box()
    body = inertials(v, f, anim.pivots, anim.indices, anim.weights, total_mass=36, resolution=40)
    assert body.volume == pytest.approx(.18, abs=.001)
    assert np.isclose(body.mass.sum(), 36) and np.linalg.eigvalsh(body.inertia).min() > 0
    model = CentroidalModel(anim.pivots, parents, body)
    groups = np.array([0, 1, 0, 2])
    rng = np.random.default_rng(35)
    r, root = anim.rotations, anim.roots
    r[:] = Rotation.from_rotvec(.3 * rng.normal(size=(r.size // 9, 3))).as_matrix().reshape(r.shape)
    dt = np.linspace(.027, .042, len(r))
    time = dt.cumsum() - dt[0]
    off = .005 * rng.normal(size=r.shape[:2] + (3,))
    off[:, 0] = 0
    root += rng.normal(size=root.shape)
    ctr, _ = model.sample(model.coordinates(r, root, off))
    state = linearize(model, anim.pivots, groups, r, off, ctr, time)
    np.testing.assert_allclose(state.root, root, atol=1.e-11)
    sole = Sole.from_skin(v, anim.pivots, anim.indices, anim.weights, np.arange(len(v)))
    np.testing.assert_allclose(sole.sample(state), elastic_surface(v, parents, anim, off), atol=1.e-11)
    h = 1.e-6
    angular = rng.normal(size=(3, 3))
    dr = Rotation.from_rotvec(h * angular).as_matrix()[groups] @ r[:1]
    poses = np.concatenate([r[:1], dr], axis=0)
    two = model.coordinates(poses, root[[0, 0]], off[[0, 0]])
    _, momentum = model.sample(two, np.array([0., h]))
    # The check uses mj_subtreeVel, separate from the matrix in the solver.
    np.testing.assert_allclose(state.angular[0] @ angular.ravel(), momentum[0] / 36, atol=2.e-6)


def test_spin_keeps_articulation_endpoints_and_centroid():
    v, f, parents, anim = box()
    body = inertials(v, f, anim.pivots, anim.indices, anim.weights, resolution=24)
    m = CentroidalModel(anim.pivots, parents, body)
    r, root = anim.rotations, anim.roots
    t = np.linspace(0., .59, len(root)) ** 1.05
    r[:, 1] = Rotation.from_euler("x", np.sin(t[:, None] * 5.) * .42).as_matrix()
    r[:, 3] = Rotation.from_euler("zy", np.stack([.8 * t, np.sin(t * 6.) * .31], axis=1)).as_matrix()
    shifts = np.zeros(r.shape[:2] + (3,))
    target, _ = m.sample(m.coordinates(r, root, shifts))
    fixed, roots = conserve_spin(m, r, root, shifts, t, [(2, 16)], tolerance=1.e-9)
    np.testing.assert_array_equal(fixed[[0, 2, 16, 18]], r[[0, 2, 16, 18]])
    np.testing.assert_allclose(fixed.swapaxes(2, 3) @ fixed[:, parents], r.swapaxes(2, 3) @ r[:, parents], atol=1.e-12)
    ct, h, _ = m.momentum_operator(fixed, shifts, roots, t, np.zeros(len(parents), dtype=int))
    np.testing.assert_allclose(ct, target, atol=1.e-10)
    assert np.max(np.ptp(h[2:16], axis=0)) < 2.e-9


def test_motion_projection_and_glb_clock(tmp_path):
    v, f, p, a = box()
    unit = 1.7 / REST_HEIGHT
    origin = np.array([500., 500., 0.])
    v = origin + v / unit
    a = replace(a, pivots=origin + a.pivots / unit, roots=origin + a.roots / unit)
    times = np.arange(len(a.roots)) / 24.
    times[6:13] = np.linspace(times[6], times[12], 7) + [0., .01, .009, .008, .002, .001, 0.]
    use = np.ones((len(times), 4), bool)
    use[7:12] = False
    schedule = Schedule(times, use, .02 * ~use, ((6, 12),), np.full((1, 3), .04), slip_speed=.025)
    a.roots[7:12, 2] += 22
    a.roots[:, 1] += np.interp(times, times[[0, 6, 12, 18]], [0, 12, 58, 69])
    base = a.roots.copy()
    q = project_motion(
        v, f, p, a, np.zeros(4, dtype=int), [[i] for i in np.flatnonzero(v[:, 2] == 0)],
        schedule, resolution=20, subdivisions=3, steps=10, dense_steps=6,
    )
    np.testing.assert_array_equal(base, a.roots)
    np.testing.assert_allclose(q.animation.roots[0], base[0], atol=1.e-9)
    np.testing.assert_allclose(q.times_s[q.source_keys], times)
    i, j = q.source_keys[[6, 12]]
    t = q.times_s[i:j + 1] - times[6]
    arc = q.centroid_m[i:j + 1]
    np.testing.assert_allclose(-2 * np.polyfit(t, arc[:, 2], 2)[0], 9.81, atol=1.e-7)
    np.testing.assert_allclose(np.diff(arc[:, 1]) / np.diff(t), np.full(len(t)-1, np.ptp(arc[:, 1]) / t[-1]), atol=1.e-7)
    assert arc[-1, 1] - arc[0, 1] > .035
    verts = elastic_surface(v, p, q.animation, q.offsets)
    assert (verts[:, :, 2] >= -1.e-7).all()
    before = np.linalg.norm(np.diff(a.roots[:7, :2], axis=0), axis=1).sum()
    patch = verts[:i + 1, ::2]
    # Keep all corners of a flat base planted. Compare the same material
    # on either side of each interval and bound total drift of every corner.
    close = np.maximum(patch[1:, :, 2], patch[:-1, :, 2])
    contact = np.exp(-close * unit / .004)
    contact /= contact.sum(1, keepdims=True)
    delta = np.diff(patch[:, :, :2], axis=0)
    path_length = (contact * np.linalg.norm(delta, axis=2)).sum()
    assert path_length < before
    assert np.max(np.linalg.norm(patch[-1, :, :2] - patch[0, :, :2], axis=1)) < .3 * before
    pred = RigMotionPrediction([RigJoint(k, str(k), "limb", int(j), a.pivots[k], np.ones(3)) for k, j in enumerate(p)])
    path = tmp_path / "flight.glb"
    export_prediction_to_glb(v, f, pred, path, animation=q.animation, link_offsets=q.offsets, times_s=q.times_s)
    _, _, clock, surface = replay(path, subdivisions=2)
    np.testing.assert_allclose(clock[::2], q.times_s, atol=1.e-7)
    np.testing.assert_allclose(surface[::2], verts, atol=.0002)
    with pytest.raises(ValueError, match="clock"):
        export_prediction_to_glb(v, f, pred, path, animation=q.animation, times_s=np.array([0., 1., 1. + 1.e-10]))


def test_contact_transfers_and_bad_constraints():
    cfg = Schedule(
        np.arange(5.), np.array([[1, 0], [1, 0], [0, 1], [0, 1], [1, 0]], bool),
        np.zeros((5, 2)), (), np.full((2, 3), .1),
    )
    dense = refine_schedule(cfg, np.linspace(0, 4, 17), 4)
    np.testing.assert_array_equal(dense.stance[::4], cfg.stance)
    assert dense.stance.any(1).all() and not dense.airborne().any()
    assert not np.any(dense.clearance[dense.stance])
    with pytest.raises(ValueError, match="support"):
        replace(cfg, flights=((1, 3),)).airborne()
    with pytest.raises(ValueError, match="overlapping"):
        replace(cfg, flights=((1, 3), (1, 3))).airborne()
    v, f, _, a = box()
    with pytest.raises(ValueError, match="weights"):
        inertials(v, f, a.pivots, a.indices, a.weights * 2)
