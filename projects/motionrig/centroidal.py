"""Optional MuJoCo projection of animation keys, in metres, seconds and Z-up.

A skinned surface has no specified mass. Partition a uniform solid by its skin
weights and integrate the segment moments in the rest frame. Use the articulated
model for centroidal dynamics. Ball joints carry orientation and three slides
reproduce the small measured deviations from a rigid skeleton. This is a
kinematic inverse problem, not a torque-driven controller.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import mujoco as mj
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def _ray_fill(vertices, faces, shape, axis):
    """Voxelize by crossings in one direction. Exclude rays with odd parity."""
    order = np.roll(np.arange(3), -axis)
    tri = vertices[faces][:, :, order]
    size = shape[order]
    low = np.maximum(np.ceil(tri[:, :, :2].min(axis=1)).astype(int), 0)
    high = np.minimum(np.floor(tri[:, :, :2].max(axis=1)).astype(int), size[:2] - 1)
    width = np.maximum(0, high - low + 1)
    count = width.prod(axis=1)
    hit = np.zeros(size, dtype=np.uint8)
    if count.sum() > 50_000_000:
        raise ValueError("Reduce grid size or simplify the mesh first")
    index = np.repeat(np.arange(len(tri)), count)
    r = np.arange(len(index)) - np.repeat(np.cumsum(count) - count, count)
    u, v = np.divmod(r, width[index, 1])
    x, y = low[index].T + [u, v]
    a, b, c = tri[index].transpose(1, 2, 0)
    ab = b - a
    ac = c - a
    det = ab[0] * ac[1] - ab[1] * ac[0]
    good = np.abs(det) > 1e-12
    denom = np.where(good, det, 1.0)
    h = ((x - a[0]) * ac[1] - (y - a[1]) * ac[0]) / denom
    k = ((y - a[1]) * ab[0] - (x - a[0]) * ab[1]) / denom
    good &= (h >= 0) & (k >= 0) & (h + k <= 1)
    depth = np.ceil((a[2] + h * ab[2] + k * ac[2])[good]).astype(int)
    np.bitwise_xor.at(hit, (x[good], y[good], depth.clip(0, size[2] - 1)), 1)
    filled = np.bitwise_xor.accumulate(hit, axis=2)
    filled[filled[:, :, -1] != 0] = 0
    return filled.transpose(np.argsort(order))


def interior(vertices, faces, resolution=110):
    """Require agreement from two of three orthogonal parity sweeps."""
    if not isinstance(resolution, int) or not 8 <= resolution <= 256:
        raise ValueError("Expected an integer resolution in [8, 256]")
    extent = np.ptp(vertices, axis=0)
    pitch = extent.max() / resolution
    if np.any(extent <= 0) or not np.isfinite(extent).all():
        raise ValueError("Need a finite mesh with volume")
    shape = np.ceil(extent / pitch).astype(int) + 3
    origin = vertices.min(axis=0) - np.array([1.473, 1.501, 1.527]) * pitch
    coords = (vertices - origin) / pitch
    voxels = sum(_ray_fill(coords, faces, shape, axis) for axis in range(3))
    points = np.argwhere(voxels >= 2) * pitch + origin
    if len(points) < 64:
        raise ValueError("Insufficient closed volume to infer mass")
    return points, pitch


@dataclass(frozen=True)
class Inertials:
    mass: np.ndarray
    offset: np.ndarray
    inertia: np.ndarray
    grid_spacing: float
    volume: float


def inertials(vertices, faces, pivots, indices, weights, total_mass=1.0, resolution=110):
    """Transfer nearest surface weights to occupied cells, then integrate."""
    if total_mass <= 0 or not np.isfinite(total_mass):
        raise ValueError("Invalid mass")
    if indices.shape != weights.shape or len(vertices) != len(weights):
        raise ValueError("Expected one skin row per rest vertex")
    if np.any(indices < 0) or np.any(indices >= len(pivots)):
        raise ValueError("Invalid skin index")
    if (weights < 0).any() or not np.allclose(weights.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Invalid weights")
    points, pitch = interior(vertices, faces, resolution)
    near = cKDTree(vertices).query(points)[1]
    count = len(pivots)
    ids = indices[near].ravel()
    m = weights[near].ravel().astype(float)
    x = np.repeat(points, indices.shape[1], axis=0) - pivots[ids]

    def integrate(value):
        return np.bincount(ids, m * value, minlength=count)

    volume = integrate(1)
    # A nondeforming tip may have no skin support. Keep its inertia positive.
    positive = np.maximum(volume, len(points) * 1e-7)
    offset = np.stack([integrate(a) for a in x.T], axis=1) / positive[:, None]
    x -= offset[ids]
    mass = positive * (total_mass / positive.sum())
    cov = np.array([[integrate(a * b) for a in x.T] for b in x.T]).transpose(2, 0, 1)
    cov = cov / positive[:, None, None] + np.eye(3) * (pitch**2 / 12)
    inertia = mass[:, None, None] * (np.trace(cov, axis1=1, axis2=2)[:, None, None] * np.eye(3) - cov)
    return Inertials(mass, offset, inertia, pitch, len(points) * pitch**3)


def _fmt(x):
    return " ".join(format(float(v), ".15g") for v in x)


class CentroidalModel:
    """MuJoCo tree using world-aligned rest axes and parent-local offsets."""

    def __init__(self, pivots, parents, body, gravity=9.81):
        if parents[0] != -1 or any(p < 0 or p >= j for j, p in enumerate(parents[1:], 1)):
            raise ValueError("Need a single parent-first tree")
        self.parents = np.asarray(parents)
        self.body = body
        root = ET.Element("mujoco")
        ET.SubElement(root, "option", gravity=_fmt([0, 0, -gravity]), integrator="RK4")
        world = ET.SubElement(root, "worldbody")
        nodes = []
        for j, p in enumerate(parents):
            pos = pivots[j] if p < 0 else pivots[j] - pivots[p]
            node = ET.SubElement(world if p < 0 else nodes[p], "body", name=f"b{j}", pos=_fmt(pos))
            nodes.append(node)
            # Principal moments avoid tiny off-diagonal reconstruction errors
            # on low-mass end sites in MuJoCo's fullinertia XML conversion.
            moments, axes = np.linalg.eigh(body.inertia[j])
            if np.linalg.det(axes) < 0:
                axes[:, 0] *= -1
            quat = Rotation.from_matrix(axes).as_quat(scalar_first=True)
            ET.SubElement(node, "inertial", pos=_fmt(body.offset[j]), quat=_fmt(quat),
                          mass=str(float(body.mass[j])), diaginertia=_fmt(moments))
            if p < 0:
                ET.SubElement(node, "freejoint")
            else:
                for axis in np.eye(3):
                    ET.SubElement(node, "joint", type="slide", axis=_fmt(axis))
                ET.SubElement(node, "joint", type="ball")
        self.xml = ET.tostring(root, encoding="unicode")
        self.model = mj.MjModel.from_xml_string(self.xml)
        self.data = mj.MjData(self.model)
        self.ids = np.array([self.model.body(f"b{j}").id for j in range(len(parents))])
        self.order = np.argsort(self.ids)
        self.gravity = np.array(self.model.opt.gravity)

    def coordinates(self, rotations, root, offsets):
        local = rotations.copy()
        local[:, 1:] = rotations[:, self.parents[1:]].swapaxes(-2, -1) @ rotations[:, 1:]
        q = np.empty((*local.shape[:2], 7))
        q[:, :, :3] = offsets
        q[:, 0, :3] = root
        q[:, :, 3:] = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_quat(scalar_first=True).reshape(*q.shape[:2], 4)
        return q[:, self.order].reshape(len(root), -1)

    def sample(self, coordinates, times=None):
        """Return whole-body centre and, optionally, angular momentum."""
        m, d = self.model, self.data
        c = np.empty((len(coordinates), 3))
        angular = None
        if times is not None:
            if len(times) != len(c) or len(c) < 2 or np.any(np.diff(times) <= 0):
                raise ValueError("Need increasing timestamps")
            angular = np.empty_like(c)
        for i, x in enumerate(coordinates):
            d.qpos[:] = x
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            c[i] = d.subtree_com[self.ids[0]]
            if times is not None:
                left, right = max(i - 1, 0), min(len(c) - 1, i + 1)
                mj.mj_differentiatePos(m, d.qvel, times[right] - times[left], coordinates[left], coordinates[right])
                mj.mj_comVel(m, d)
                mj.mj_subtreeVel(m, d)
                angular[i] = d.subtree_angmom[self.ids[0]]
        return c, angular

    def ballistic(self, times, start, end):
        """Roll out the decoupled centroid with gravity and no contact forces."""
        dt = np.diff(times)
        if len(dt) < 1 or np.any(dt <= 0):
            raise ValueError("A flight needs two ordered endpoints")
        duration = dt.sum()
        model = mj.MjModel.from_xml_string(
            f'<mujoco><option gravity="{_fmt(self.gravity)}" integrator="RK4"/>'
            '<worldbody><body><freejoint/><geom type="sphere" size=".01" mass="1"/></body></worldbody></mujoco>'
        )
        data = mj.MjData(model)
        data.qpos[:3] = start
        data.qvel[:3] = (end - start) / duration - self.gravity * (duration / 2)
        out = [np.array(start)]
        for step in dt:
            model.opt.timestep = float(step)
            mj.mj_step(model, data)
            out.append(data.qpos[:3].copy())
        if not np.allclose(out[-1], end, atol=1e-8, rtol=0):
            raise RuntimeError("Centroid rollout missed the landing")
        return np.asarray(out)

    def momentum_operator(self, rotations, offsets, root, times, groups):
        """Centroid and angular momentum per unit mass in world coordinates.

        The last returned array is the instantaneous linear map from the angular
        velocities of the world rotation groups to angular momentum. Translation
        drops out because momentum is taken about the moving centre of mass.
        """
        q = self.coordinates(rotations, root, offsets)
        m, d = self.model, self.data
        total = self.body.mass.sum()
        c = np.empty_like(root, dtype=float)
        h = np.empty((len(root) - 1, 3))
        operator = np.empty((len(root), 3, m.nv))
        for i, x in enumerate(q):
            d.qpos[:] = x
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            c[i] = d.subtree_com[self.ids[0]]
            mj.mj_angmomMat(m, d, operator[i], int(self.ids[0]))
            if i:
                mj.mj_differentiatePos(m, d.qvel, times[i] - times[i - 1], q[i - 1], x)
                h[i - 1] = (operator[i - 1] + operator[i]) @ d.qvel * .5
        # Angular velocities in MuJoCo are in child coordinates, relative
        # to the parent. The slides are supplied data, not free controls.
        w = np.eye(max(groups) + 1)[groups]
        w[1:] -= w[self.parents[1:]]
        angular = operator.reshape(len(q), 3, -1, 6)[:, :, self.ids - 1, 3:]
        local = np.einsum("taji,tjki->tajk", angular, rotations)
        mapping = (local.transpose(0, 1, 3, 2) @ w).swapaxes(2, 3)
        return c, h / total, mapping.reshape(len(root), 3, -1) / total
