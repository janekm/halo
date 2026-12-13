"""Register the whole character before solving local motion in unpainted film."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .eval_video_fit import _surface
from .matte_tracks import align, render
from .video_fit import Animation
from .visible_fit import fit_visible


@lru_cache(maxsize=1)
def orientations():
    """Upright turns at 15 degrees and coarse tilts about both lateral axes."""
    yaw = Rotation.from_euler("z", np.arange(0., 360., 15.)[:, None], degrees=True).as_matrix()
    tilt = Rotation.from_euler("x", np.arange(-150., 181., 30.)[:, None], degrees=True).as_matrix()
    roll = Rotation.from_euler("y", np.array([-90., -60., -30., 30., 60., 90.])[:, None], degrees=True).as_matrix()
    return np.vstack([yaw, (yaw[::3, None] @ np.concatenate([tilt, roll], axis=0)).reshape(-1, 3, 3)])


def descriptor(pair, size):
    """Centre each silhouette independently, preserving its absolute size."""
    planes, centres = [], []
    for sequence in pair:
        output, coords = [], []
        for image in sequence:
            tile = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
            hard = (tile > 51).astype(np.float32)
            strength = .67 * hard + .33 * np.clip((tile - 28.) / 175., 0., 1.)
            z = cv2.moments(hard)
            center = np.array([z["m10"], z["m01"]]) / max(1., z["m00"])
            if z["m00"] == 0:
                center[:] = (size - 1) / 2.
            shift = (size - 1) / 2. - center
            registered = cv2.warpAffine(strength, np.column_stack([np.eye(2), shift]), (size, size))
            output.append(cv2.GaussianBlur(registered, (5, 5), .87).ravel())
            coords.append((center + .5) / size)
        planes.append(output)
        centres.append(coords)
    features = np.stack(planes, axis=1)
    features /= np.maximum(1.e-6, np.linalg.norm(features, axis=2, keepdims=True))
    return features.reshape(len(output), -1), np.stack(centres, axis=1)


def templates(x, faces, *, zoom, size=64):
    center = (x.max(0) + x.min(0)) * .5
    poses = ((x - center) @ r.T + center for r in orientations())
    return descriptor(render(x, faces, poses, size=size, zoom=zoom), size)


def closest_sequence(features, bank):
    """Minimize the additive image and rotational costs over a single clip."""
    rotations = orientations()
    if len(bank) != len(rotations) or not len(features):
        raise ValueError("Expected a rotation dictionary and a nonempty movie")
    similarity = .5 * features @ bank.T
    # Chordal distance reaches four at a half turn. One weakly observed
    # frame cannot reverse the direction of the entire sequence.
    distance = np.maximum(0., 3. - rotations.reshape(len(bank), -1) @ rotations.reshape(len(bank), -1).T)
    cost = 1. - similarity + .009 * distance[0]
    paths = []
    best = cost[0]
    for frame in cost[1:]:
        paths_to = best[:, None] + .031 * distance
        paths.append(np.argmin(paths_to, axis=0))
        best = paths_to.min(axis=0) + frame
    order = [int(np.argmin(best))]
    for path in reversed(paths):
        order.append(int(path[order[-1]]))
    return np.asarray(order[::-1])


def rigid(x, faces, m, images, bank, *, zoom, size=64):
    """Use the two measured centroids, accounting for the predicted silhouette."""
    features, centers = descriptor(images, size)
    ids = closest_sequence(features, bank[0])
    movement = (centers - bank[1][ids]) * (np.ptp(x, axis=0).max() / zoom)
    offset = np.c_[movement[:, :, 0], -movement[:, :, 1].mean(1)]
    center = (x.max(0) + x.min(0)) * .5
    root = Animation(center[None], np.zeros((len(x), 1), int), np.ones((len(x), 1)),
                     orientations()[ids, None], center + offset)
    tree = np.array([-1])
    for window in (19, 13):
        surface = _surface(x, tree, root)
        prediction, confidence = align(x, faces, m, images, surface, zoom=zoom, window=window)
        root = fit_visible(x, tree, root, m, prediction, confidence, start=root.rotations, steps=5)
    return root


def local_motion(x, faces, m, images, initial, tree, bind, *, zoom):
    """Seed every link with the same world rotation, keeping rest lengths fixed."""
    root = bind.pivots[np.flatnonzero(tree < 0)[0]]
    posed = replace(
        bind, rotations=np.repeat(initial.rotations, len(tree), axis=1),
        roots=initial.roots + initial.rotations[:, 0] @ (root - initial.pivots[0]),
    )
    for window in (17, 13, 11, 9):
        y = _surface(x, tree, posed)
        prediction, confidence = align(x, faces, m, images, y, zoom=zoom, window=window)
        posed = fit_visible(x, tree, posed, m, prediction, confidence, start=posed.rotations, steps=6)
    return posed


def filter_pose(pose):
    """One centred binomial filter with polar projection back onto SO(3)."""
    def average(x):
        smooth = x.copy()
        smooth[1:-1] = (x[:-2] + 2. * x[1:-1] + x[2:]) * .25
        return smooth

    u, _, vt = np.linalg.svd(average(pose.rotations))
    u[..., -1] *= np.sign(np.linalg.det(u @ vt))[..., None]
    return replace(pose, rotations=u @ vt, roots=average(pose.roots))
