"""Tests of the callable shape adapters (`ImplicitShape`, `MembershipShape`)."""

import numpy as np
import pytest

from simgeometry import Circle, ImplicitShape, MembershipShape, Rectangle


def _disc_level_set(points):
    x, y = points
    return np.hypot(x - 0.5, y - 0.5) - 0.35


def test_implicit_disc_matches_circle():
    disc = ImplicitShape(_disc_level_set, (0.0, 0.0), (1.0, 1.0), exact=True)
    circle = Circle((0.5, 0.5), 0.35)
    points = np.array([[0.5, 0.0, 1.0, 0.5 + 0.35, 0.9], [0.5, 0.5, 0.5, 0.5, 0.1]])
    np.testing.assert_allclose(
        np.asarray(disc.level_set(points)),
        np.asarray(circle.level_set(points)),
        rtol=1e-14,
        atol=1e-14,
    )
    np.testing.assert_array_equal(
        np.asarray(disc.contains_points(points)),
        np.asarray(circle.contains_points(points)),
    )
    assert disc.contains((0.5, 0.5))
    assert not disc.contains((0.0, 0.0))
    assert disc.has_level_set and disc.level_set_exact
    assert disc.lower_bound == (0.0, 0.0) and disc.upper_bound == (1.0, 1.0)


def test_implicit_shape_works_in_boolean_and_level_set():
    a = ImplicitShape(
        lambda p: np.hypot(p[0] - 0.4, p[1] - 0.5) - 0.3,
        (0.0, 0.0),
        (1.0, 1.0),
        exact=True,
    )
    b = Circle((0.6, 0.5), 0.3)
    ring = a - b
    assert ring.has_level_set
    assert ring.contains((0.25, 0.5))
    assert not ring.contains((0.4, 0.5))
    assert not ring.contains((0.6, 0.5))
    points = np.array([[0.25, 0.4, 0.5], [0.5, 0.5, 0.5]])
    assert np.any(ring.contains_points(points))
    assert np.all(np.isfinite(ring.level_set(points)))


def test_membership_shape_matches_membership():
    def inside(points):
        x, y = points
        return x * x + y * y <= 0.25

    shape = MembershipShape(inside, (-1.0, -1.0), (1.0, 1.0))
    points = np.array([[0.0, 0.5, 1.0, 0.3], [0.0, 0.0, 0.0, 0.4]])
    assert not shape.has_level_set
    assert np.array_equal(
        np.asarray(shape.contains_points(points)),
        np.array([True, True, False, True]),
    )
    assert shape.contains((0.0, 0.0))
    assert not shape.contains((1.0, 0.0))
    with pytest.raises(NotImplementedError):
        shape.level_set(points)


def test_membership_shape_sampled_crossings():
    shape = MembershipShape(
        lambda p: np.hypot(p[0], p[1]) <= 0.4,
        (-1.0, -1.0),
        (1.0, 1.0),
    )
    hit = shape.intersect_segment((-1.0, 0.0), (1.0, 0.0), samples=128)
    assert len(hit.fractions) >= 1 and not hit.exact
    assert abs(float(hit.fractions[0]) - 0.3) < 1e-2


def test_inverted_implicit_and_membership():
    disc = ImplicitShape(_disc_level_set, (0.0, 0.0), (1.0, 1.0), inverted=True)
    assert not disc.contains((0.5, 0.5))
    assert disc.contains((0.0, 0.0))
    points = np.array([[0.5, 0.0], [0.5, 0.0]])
    assert list(np.asarray(disc.contains_points(points))) == [False, True]
    assert np.asarray(disc.level_set(points))[0] > 0.0

    outer = MembershipShape(
        lambda p: np.hypot(p[0] - 0.5, p[1] - 0.5) <= 0.35,
        (0.0, 0.0),
        (1.0, 1.0),
        inverted=True,
    )
    assert not outer.contains((0.5, 0.5))
    assert outer.contains((0.0, 0.0))


def test_empty_points_and_bad_callback_output():
    shape = ImplicitShape(
        lambda p: np.hypot(p[0], p[1]) - 1.0, (-2.0, -2.0), (2.0, 2.0)
    )
    empty = np.empty((2, 0))
    assert shape.level_set(empty).shape == (0,)
    assert shape.contains_points(empty).shape == (0,)
    wrong = ImplicitShape(lambda p: np.zeros(7), (-1.0,), (1.0,))
    with pytest.raises(ValueError, match="level_set callback must return"):
        wrong.level_set(np.array([[0.0, 1.0]]))


def test_validation_errors():
    with pytest.raises(TypeError):
        ImplicitShape(3.0, (0.0,), (1.0,))
    with pytest.raises(TypeError):
        MembershipShape(None, (0.0,), (1.0,))
    with pytest.raises(ValueError, match="ndim must be 1, 2 or 3"):
        ImplicitShape(lambda p: p[0], (0.0,), (1.0,), ndim=4)
    with pytest.raises(ValueError, match="Bounds must have 2 entries"):
        MembershipShape(lambda p: p[0] > 0, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), ndim=2)
    with pytest.raises(ValueError, match="must have the same length"):
        ImplicitShape(lambda p: p[0], (0.0, 0.0), (1.0,))
    with pytest.raises(ValueError, match="Bounds must be finite"):
        ImplicitShape(lambda p: p[0], (np.nan,), (1.0,))
    with pytest.raises(ValueError, match="upper bound must not be below"):
        ImplicitShape(lambda p: p[0], (1.0,), (0.0,))
    shape = ImplicitShape(
        lambda p: np.hypot(p[0], p[1]) - 1.0, (-2.0, -2.0), (2.0, 2.0)
    )
    with pytest.raises(ValueError, match="Expected 2 coordinates"):
        shape.contains((0.0,))
    with pytest.raises(ValueError, match="Expected 2 coordinates"):
        shape.contains((0.0, 0.0, 0.0))


def test_implicit_shape_one_and_three_dimensions():
    interval = ImplicitShape(lambda p: np.abs(p[0] - 0.5) - 0.2, (0.0,), (1.0,))
    assert interval.ndim == 1
    assert interval.contains((0.4,))
    assert not interval.contains((0.8,))

    sphere = ImplicitShape(
        lambda p: np.sqrt(p[0] ** 2 + p[1] ** 2 + p[2] ** 2) - 0.5,
        (-1.0, -1.0, -1.0),
        (1.0, 1.0, 1.0),
        exact=True,
    )
    points = np.array([[0.0, 0.9, 0.2], [0.0, 0.0, 0.2], [0.0, 0.0, 0.0]])
    assert list(np.asarray(sphere.contains_points(points))) == [True, False, True]
    with pytest.raises(NotImplementedError):
        sphere.volume()


def test_degenerate_zero_volume_bounds_and_shapes():
    shape = ImplicitShape(
        lambda p: np.abs(p[0] - 0.5) - 0.5,
        (0.5, 0.5),
        (0.5, 0.5),
    )
    assert shape.level_set(np.array([[0.5], [0.5]])).shape == (1,)
    assert shape.contains((0.5, 0.5))
    decorated = MembershipShape(
        lambda p: np.zeros(p.shape[1], dtype=bool),
        (0.0, 0.0),
        (1.0, 0.0),
    )
    assert not decorated.contains_points(np.array([[0.5], [0.0]])).any()


def test_implicit_disc_with_aperture_and_rectangle():
    """The adapter works next to primitive shapes in a collection."""
    from simgeometry import GeometryCollection

    disc = ImplicitShape(_disc_level_set, (0.0, 0.0), (1.0, 1.0), exact=True)
    plate = Rectangle((0.5, 0.5), (0.2, 1.0))
    collection = GeometryCollection({"disc": disc, "plate": plate})
    assert collection.contains((0.5, 0.5))
    labels = collection.labels(np.array([[0.3, 0.5], [0.5, 0.5]]))
    assert list(labels) == [1, 2]
