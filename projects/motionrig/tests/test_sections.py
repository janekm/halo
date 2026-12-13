"""Mesh sections can separate wrists from nearby geometry without part labels."""

import numpy as np

from projects.motionrig.sections import center_chains


def test_descending_chain_follows_forearm_past_nearby_clothing():
    # Two separate tubes. Duplicate every triangle corner as for a mesh with seams.
    points = np.array(
        [
            [x + dx, dy, z]
            for x in (0, 185)
            for z in (0, 750)
            for dx, dy in ((-20, -20), (20, -20), (20, 20), (-20, 20))
        ]
    )
    faces = []
    for start in (0, 8):
        for i in range(4):
            a, b = start + i, start + (i + 1) % 4
            faces.extend([(a, b, b + 4), (a, b + 4, a + 4)])
    vertices = points[np.array(faces).ravel()]
    triangles = np.arange(len(vertices)).reshape(-1, 3)
    parents = np.array([-1, 0, 1, 2])
    pivots = np.array([[0, 0, 650], [30, 0, 570], [155, 0, 470], [90, 0, 370]])
    corrected = center_chains(vertices, triangles, pivots, parents)
    np.testing.assert_array_equal(corrected[-1], [185, 0, 370])
    np.testing.assert_array_equal(corrected[:, 2], pivots[:, 2])
    np.testing.assert_array_equal(corrected[:2], pivots[:2])
    np.testing.assert_array_equal(pivots[-1], [90, 0, 370])
