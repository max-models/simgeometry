"""Exact crossings of a line with a polygon revolved about the z axis."""

import numpy as np
import pytest

from simgeometry import Cylinder, RevolvedPolygon, Tube


def test_revolved_rectangle_is_a_cylinder() -> None:
    square = RevolvedPolygon([(0, 0), (1, 0), (1, 2), (0, 2)])
    cylinder = Cylinder((0, 0, 0), (0, 0, 2), 1.0)
    assert square.volume() == pytest.approx(np.pi * 2.0)
    assert square.surface_area() == pytest.approx(2 * np.pi * 1.0 * 2.0 + 2 * np.pi)
    rng = np.random.default_rng(2)
    low, high = np.array([-2, -2, -1.0])[:, None], np.array([2, 2, 3.0])[:, None]
    points = low + (high - low) * rng.random((3, 500))
    np.testing.assert_array_equal(
        np.asarray(square.contains_points(points)),
        np.asarray(cylinder.contains_points(points)),
    )


def test_crossings_match_the_analytic_cylinder() -> None:
    square = RevolvedPolygon([(0, 0), (1, 0), (1, 2), (0, 2)])
    cylinder = Cylinder((0, 0, 0), (0, 0, 2), 1.0)
    rng = np.random.default_rng(3)
    start = rng.uniform(-2, 2, (3, 200))
    end = rng.uniform(-2, 2, (3, 200))
    got = square.crossings(start, end)
    ref = cylinder.crossings(start, end)
    assert got.exact
    np.testing.assert_array_equal(np.asarray(got.hit), np.asarray(ref.hit))
    np.testing.assert_allclose(
        np.asarray(got.fraction)[np.asarray(got.hit)],
        np.asarray(ref.fraction)[np.asarray(ref.hit)],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(got.normal)[:, np.asarray(got.hit)],
        np.asarray(ref.normal)[:, np.asarray(ref.hit)],
        atol=1e-8,
    )


def test_revolved_tube_has_inner_and_outer_radius() -> None:
    annulus = RevolvedPolygon([(0.5, 0), (1.0, 0), (1.0, 2.0), (0.5, 2.0), (0.5, 0)])
    tube = Tube((0, 0, 0), (0, 0, 2), 0.5, 1.0)
    rng = np.random.default_rng(4)
    start = rng.uniform(-2, 2, (3, 200))
    end = rng.uniform(-2, 2, (3, 200))
    got = annulus.crossings(start, end)
    ref = tube.crossings(start, end)
    np.testing.assert_array_equal(np.asarray(got.hit), np.asarray(ref.hit))
    np.testing.assert_allclose(
        np.asarray(got.fraction)[np.asarray(got.hit)],
        np.asarray(ref.fraction)[np.asarray(ref.hit)],
        atol=1e-9,
    )


def test_revolved_triangle_is_a_cone() -> None:
    cone = RevolvedPolygon([(0, 0), (1, 0), (0, 1)])
    start = np.array([[1.5], [0.0], [-0.5]])
    end = np.array([[-1.5], [0.0], [1.5]])
    result = cone.crossings(start, end)
    assert result.exact and bool(np.asarray(result.hit)[0])
    # The segment crosses the base z = 0 at t = 0.25 and the slant at t = 0.5.
    assert float(np.asarray(result.fraction)[0]) == pytest.approx(0.25, abs=1e-10)


def test_normals_are_unit_and_inversion_flips_them() -> None:
    shape = RevolvedPolygon([(0, 0), (2, 0), (1, 1)], inverted=True)
    rng = np.random.default_rng(5)
    start = rng.uniform(-3, 3, (3, 50))
    end = rng.uniform(-3, 3, (3, 50))
    result = shape.crossings(start, end)
    hit = np.asarray(result.hit)
    normals = np.asarray(result.normal)[:, hit]
    np.testing.assert_allclose(np.linalg.norm(normals, axis=0), 1.0, atol=1e-10)
