"""Outlines of plane sections, in plane and world coordinates, and their 3D view."""

import numpy as np
import pytest

pytest.importorskip("skimage")

from simgeometry import Cuboid, Sphere
from simgeometry.shapes import _signed_area


def _shell():
    return Sphere((0, 0, 0), 1) - Sphere((0, 0, 0), 0.55)


def test_oblique_section_of_a_sphere_is_a_circle_in_the_plane():
    origin, normal = np.array([0.1, -0.2, 0.3]), np.array([1.0, 2.0, -0.5])
    section = Sphere((0, 0, 0), 1).slice(origin=origin, normal=normal)
    unit = normal / np.linalg.norm(normal)
    offset = float(origin @ unit)
    centre, radius = offset * unit, np.sqrt(1 - offset**2)

    (loop,) = section.outlines(world=True)
    assert loop.shape[0] == 3 and loop.shape[1] > 100
    np.testing.assert_allclose(unit @ loop, offset, atol=1e-12)
    np.testing.assert_allclose(
        np.linalg.norm(loop - centre[:, None], axis=0), radius, atol=2e-3
    )
    (local,) = section.outlines()
    np.testing.assert_allclose(section.to_world(local), loop)
    assert _signed_area(local) > 0


def test_section_of_a_shell_has_an_outer_loop_and_a_hole():
    outer, hole = sorted(_shell().slice(z=0.2).outlines(), key=_signed_area)[::-1]
    assert _signed_area(outer) > 0 > _signed_area(hole)
    np.testing.assert_allclose(np.hypot(*outer), np.sqrt(1 - 0.04), atol=2e-3)
    np.testing.assert_allclose(np.hypot(*hole), np.sqrt(0.55**2 - 0.04), atol=2e-3)


def test_axis_aligned_section_keeps_the_remaining_axes():
    box = Cuboid((1, 0.5, 1.5), (2, 1, 3))  # [0, 2] x [0, 1] x [0, 3]
    section = box.slice(y=0.5)
    assert section.axis_names == ("x", "z")
    (loop,) = section.outlines(max_spacing=0.05)
    assert np.all(np.hypot(*np.diff(loop, axis=1)) <= 0.05 + 1e-12)
    np.testing.assert_allclose(loop.min(axis=1), (0, 0), atol=0.05)
    np.testing.assert_allclose(loop.max(axis=1), (2, 3), atol=0.05)
    (world,) = section.outlines(world=True)
    np.testing.assert_allclose(world[1], 0.5)


def test_sections_missing_the_shape_or_of_2d_shapes_have_no_outlines():
    assert (
        Sphere((0, 0, 0), 1).slice(origin=(0, 0, 2), normal=(0, 0, 1)).outlines() == []
    )
    from simgeometry import Circle

    with pytest.raises(NotImplementedError, match="2D section"):
        Circle((0, 0), 1).slice(x=0).outlines()
    with pytest.raises(ValueError, match="positive"):
        Sphere((0, 0, 0), 1).slice(z=0).outlines(max_spacing=0)
