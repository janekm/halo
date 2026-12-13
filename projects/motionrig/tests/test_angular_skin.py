"""Check the differential against finite rotations of an independent forward skin."""

from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from projects.motionrig.angular_skin import hierarchy, refine, response
from projects.motionrig.eval_video_fit import _surface
from projects.motionrig.rignet_data import read_parents
from projects.motionrig.rignet_mesh import canonical, geometry_hash
from projects.motionrig.rignet_report import contrast, decision, read_complete, reduction
from projects.motionrig.tests.test_capture_fit import branch


def test_expected_strain_matches_finite_central_difference():
    x, parents, motion = branch()
    joints = motion.pivots
    weights = np.zeros((len(x), len(joints)))
    np.add.at(weights, (np.arange(len(x))[:, None], motion.indices), motion.weights)
    descendant = hierarchy(torch.tensor(parents)).numpy()
    edges = np.array([[2, 18], [22, 50], [45, 80], [61, 73], [54, 67]])
    s, t = edges.T
    factors = response(torch.tensor(x), torch.tensor(joints), torch.tensor(edges)).numpy()
    expected = factors * ((weights[s] - weights[t]) @ descendant) ** 2
    eps = 1e-5
    for joint in range(1, len(parents)):
        probes = np.concatenate([np.eye(3), -np.eye(3)]) * eps
        rotations = np.tile(np.eye(3), (6, len(joints), 1, 1))
        rotations[:, descendant[:, joint] == 1] = Rotation.from_rotvec(probes).as_matrix()[:, None]
        y = _surface(x, parents, replace(motion, rotations=rotations))
        lengths = np.linalg.norm(y[:, s] - y[:, t], axis=-1) / np.linalg.norm(x[s] - x[t], axis=-1)
        change = (lengths[:3] - lengths[3:]) / (2 * eps)
        np.testing.assert_allclose(np.sum(change**2, axis=0), expected[:, joint], atol=1e-8)
    np.testing.assert_array_equal(expected[:, 0], 0)
    with pytest.raises(ValueError):
        hierarchy(torch.tensor([-1, 2, 1]))


@pytest.mark.parametrize("balance", [False, True])
def test_angular_cap_and_sparse_skin_are_scale_invariant(balance):
    x, p, m = branch()
    v, j, tree = map(torch.from_numpy, (x, m.pivots, p))
    w = torch.zeros((len(x), len(p)), dtype=v.dtype)
    w.scatter_add_(1, torch.tensor(m.indices), torch.tensor(m.weights))
    f = torch.arange(len(v)).reshape(3, -1).T
    first = refine(v, f, j, tree, w, steps=6, balance=balance)
    second = refine(v * .01, f, j * .01, tree, w, steps=6, balance=balance)
    assert (first >= 0).all() and ((first > 0).sum(1) <= 4).all()
    torch.testing.assert_close(first.sum(1), torch.ones_like(first[:, 0]))
    torch.testing.assert_close(first, second, rtol=1e-6, atol=1e-9)
    dist = (v[:, None] - j).norm(dim=2)
    h = hierarchy(tree).to(v)
    ratio = (((first - w) @ h) * dist).norm() / ((w @ h) * dist).norm()
    assert 1e-5 < ratio <= .02500001


def test_read_data_without_unpickling():
    for a in (np.array([-1, 0, 1]), np.array([None, 0, 1], dtype=object)):
        buf = BytesIO()
        np.savez(buf, parents=a)
        np.testing.assert_array_equal(read_parents(buf.getvalue()), [-1, 0, 1])
    buf = BytesIO()
    np.savez(buf, parents=np.array([None, "not a joint"], dtype=object))
    with pytest.raises(ValueError):
        read_parents(buf.getvalue())
    v = np.array([[0., 0., -1.], [4., 1., 1.], [2., 2., 2.]])
    y, linear, offset = canonical(v)
    np.testing.assert_allclose(v * linear + offset, y)
    np.testing.assert_allclose(y, canonical(10 * v + 7)[0])
    assert np.ptp(y, 0).max() == 750 and y[:, 2].min() == 0 and linear[1] < 0
    assert geometry_hash(y) == geometry_hash(y[[2, 2, 1, 0]])


def test_paired_median_and_decision(tmp_path):
    x = np.array([4., 5., 20.])
    y = np.array([19., 2., 5.])
    result = contrast(x, y, np.tile(np.arange(3), (150, 1)))
    assert result["median_ci95"] == [3., 3.] and result["positive"] == 2
    assert np.median(x) - np.median(y) == 0
    assert decision(result, .02, .021, .95)
    assert not decision(result, .02, .021, .94)
    assert not decision(result, .04, .021, 1.)
    assert not decision({"median_ci95": [0., 1.]}, .02, .021, 1.)
    np.testing.assert_array_equal(reduction(np.array([0., 2.]), np.array([0., 1.])), [0, 50])
    path = tmp_path / "rows"
    path.write_text('{"model":"1"}\n')
    with pytest.raises(ValueError, match="complete official"):
        read_complete(path, path)


def test_balanced_seams_preserve_distinct_influences_and_require_area():
    x, p, m = branch()
    v, j, tree = map(torch.from_numpy, (x, m.pivots, p))
    w = torch.zeros((len(x), len(p)), dtype=v.dtype)
    w.scatter_add_(1, torch.tensor(m.indices), torch.tensor(m.weights))
    v[0] = v[-1]
    w[[0, -1]] = torch.eye(len(p), dtype=w.dtype)[:2]
    faces = torch.arange(len(v)).reshape(3, -1).T
    solved = refine(v, faces, j, tree, w, steps=5, balance=True)
    torch.testing.assert_close(solved[[0, -1]], w[[0, -1]])
    with pytest.raises(ValueError, match="positive-area"):
        refine(v, torch.tensor([[0, 1, 1]]), j, tree, w, steps=1, balance=True)
