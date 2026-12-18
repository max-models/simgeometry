"""EmitterTip and EmitterTip2D: membership, exact level sets, bounds, sizes, outlines."""

from __future__ import annotations

import numpy as np
import pytest
from mpiarray.grid import Grid

from simgeometry import EmitterTip, EmitterTip2D

RNG = np.random.default_rng(11)
OBLIQUE = np.array([2.0, -1.0, 2.0]) / 3.0

TIPS = {
    "z": EmitterTip((0, 0, 0), (0, 0, 1.0), 0.1, 30.0),
    "sharp": EmitterTip((0, 0, 0), (0, 0, 1.0), 0.02, 15.0),
    "blunt": EmitterTip((0, 0, 0), (0, 0, 0.5), 0.3, 60.0),
    "oblique": EmitterTip(
        (0.1, 0.2, -0.3), np.add((0.1, 0.2, -0.3), OBLIQUE), 0.05, 40.0
    ),
    "down x": EmitterTip((1.0, 0, 0), (0.2, 0, 0), 0.08, 25.0),
    "microns": EmitterTip((0, 0, 0), (0, 0, 500e-6), 10e-6, 30.0),
}

SLICES = {
    "x up": EmitterTip2D(0, 0.0, 0.0, 1.0, 0.1, 30.0),
    "y down": EmitterTip2D(1, 0.3, 1.2, 0.4, 0.05, 45.0),
    "x down shifted": EmitterTip2D(0, -0.2, 0.5, -0.5, 0.2, 20.0),
}


def _profile(tip, count=200_001):
    """Dense ``(depth, across >= 0)`` points on the boundary of a tip's profile."""
    profile = tip._profile
    top = np.arcsinh(profile.base_radius / profile.b)
    # uniform in the parameter is finest at the apex; add a uniform-in-depth set
    param = np.linspace(0.0, top, count)
    arc = np.column_stack(
        (profile.a * (np.cosh(param) - 1.0), profile.b * np.sinh(param))
    )
    depth = np.linspace(0.0, profile.height, count)
    more = np.column_stack((depth, profile.radius(depth)))
    rim = np.linspace(0.0, profile.base_radius, count)
    base = np.column_stack((np.full(count, profile.height), rim))
    return np.concatenate((arc, more, base))


def _depth_radial(tip, points):
    """Depth behind the apex and distance from the axis of 3D points."""
    axis = np.asarray(tip.axis)
    relative = points - np.asarray(tip.apex)[:, None]
    along = axis @ relative
    radial = np.linalg.norm(relative - np.outer(axis, along), axis=0)
    return -along, radial


def _box_points(shape, n, pad):
    lower = np.asarray(shape.lower_bound) - pad
    upper = np.asarray(shape.upper_bound) + pad
    return RNG.uniform(lower[:, None], upper[:, None], (len(lower), n)), np.prod(
        upper - lower
    )


def _scale(shape):
    return float(np.max(np.subtract(shape.upper_bound, shape.lower_bound)))


@pytest.mark.parametrize("name", TIPS)
def test_contains_and_level_set_signs_agree(name):
    tip = TIPS[name]
    points, _ = _box_points(tip, 20000, pad=0.2 * _scale(tip))
    values = tip.level_set(points)
    inside = tip.contains_points(points)
    clear = np.abs(values) > 1e-12 * _scale(tip)
    np.testing.assert_array_equal((values < 0)[clear], inside[clear])
    assert inside.any() and not inside.all()
    assert tip.has_level_set and tip.level_set_exact
    for point in points[:, :20].T:
        assert tip.contains(point) == bool(tip.contains_points(point[:, None])[0])


@pytest.mark.parametrize("name", TIPS)
def test_level_set_is_the_exact_distance(name):
    spatial = pytest.importorskip("scipy.spatial")
    tip = TIPS[name]
    scale = _scale(tip)
    boundary = _profile(tip)
    points, _ = _box_points(tip, 3000, pad=0.5 * scale)
    # and points crowded around the apex, where the curvature is largest
    apex = np.asarray(tip.apex)[:, None]
    near = apex + RNG.normal(0.0, 2.0 * tip.apex_radius, (3, 2000))
    points = np.concatenate((points, near), axis=1)
    depth, radial = _depth_radial(tip, points)
    reference, _ = spatial.cKDTree(boundary).query(np.column_stack((depth, radial)))
    values = np.abs(tip.level_set(points))
    gap = np.max(
        np.linalg.norm(np.diff(boundary[: len(boundary) // 3], axis=0), axis=1)
    )
    # the samples overestimate the distance by at most half a gap
    assert np.all(values <= reference + 1e-12 * scale)
    assert np.all(reference - values <= gap)


@pytest.mark.parametrize("name", TIPS)
def test_surface_points_are_on_the_zero_level(name):
    tip = TIPS[name]
    profile = tip._profile
    depth = profile.height * np.linspace(0.0, 1.0, 101) ** 2
    axis = np.asarray(tip.axis)
    u = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    angle = np.linspace(0, 2 * np.pi, 7)
    ring = np.outer(u, np.cos(angle)) + np.outer(v, np.sin(angle))
    points = (
        np.asarray(tip.apex)[:, None, None]
        - axis[:, None, None] * depth[None, :, None]
        + profile.radius(depth)[None, :, None] * ring[:, None, :]
    ).reshape(3, -1)
    np.testing.assert_allclose(tip.level_set(points), 0.0, atol=1e-12 * _scale(tip))


def test_special_points_on_and_off_the_axis():
    tip = TIPS["z"]
    a, b = tip._profile.a, tip._profile.b
    centre_of_curvature = 1.0 - tip.apex_radius
    points = np.array(
        [
            [0, 0, 1.3],  # in front of the apex, on the axis
            [0, 0, 1.0 + a],  # on the centre plane, on the axis
            [0.4, 0, 1.0 + a],  # on the centre plane, off the axis
            [0.2, 0, 1.0 + 3 * a],  # beyond the centre plane
            [0, 0, centre_of_curvature + 1e-9],  # inside, nearest point the apex
            [0, 0, 0.6],  # inside, deep: the ring of nearest points
            [0, 0, -0.2],  # below the base, on the axis
            [2.0, 0, -0.5],  # below and beside the base rim
        ],
        dtype=float,
    ).T
    values = tip.level_set(points)
    assert values[0] == pytest.approx(0.3)
    assert values[1] == pytest.approx(a)
    assert values[4] == pytest.approx(-tip.apex_radius, rel=1e-6)
    assert values[6] == pytest.approx(0.2)
    rim = tip.base_radius
    assert values[7] == pytest.approx(np.hypot(2.0 - rim, 0.5))
    # deep on the axis: the distance to the ring, smaller than to the apex and the base
    x0 = a + 0.4
    x = a * a * x0 / (a * a + b * b)
    ring = np.hypot(x0 - x, b * np.sqrt((x / a) ** 2 - 1))
    assert values[5] == pytest.approx(-min(ring, 0.6))
    assert -values[5] < 0.4
    # a point just off the axis agrees with the axis value
    nudged = points[:, 5] + np.array([1e-12, 0, 0])
    assert tip.level_set(nudged[:, None])[0] == pytest.approx(values[5], abs=1e-9)


@pytest.mark.parametrize("name", TIPS)
def test_monte_carlo_volume(name):
    tip = TIPS[name]
    n = 400_000
    points, box_volume = _box_points(tip, n, pad=0.0)
    fraction = float(np.mean(tip.contains_points(points)))
    sigma = box_volume * np.sqrt(fraction * (1 - fraction) / n)
    assert fraction * box_volume == pytest.approx(tip.volume(), abs=4 * sigma)


@pytest.mark.parametrize("name", TIPS)
def test_surface_area_by_quadrature(name):
    tip = TIPS[name]
    profile = tip._profile
    depth = profile.height * np.linspace(0.0, 1.0, 400_001) ** 2
    rho = profile.radius(depth)
    slant = np.hypot(np.diff(depth), np.diff(rho))
    lateral = np.sum(np.pi * (rho[1:] + rho[:-1]) * slant)
    assert tip.surface_area() == pytest.approx(
        lateral + np.pi * tip.base_radius**2, rel=1e-8
    )


@pytest.mark.parametrize("name", TIPS)
def test_bounding_box_is_exact(name):
    tip = TIPS[name]
    profile = tip._profile
    depth = profile.height * np.linspace(0.0, 1.0, 4001) ** 2
    axis = np.asarray(tip.axis)
    u = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    angle = np.linspace(0, 2 * np.pi, 721)
    ring = np.outer(u, np.cos(angle)) + np.outer(v, np.sin(angle))
    surface = (
        np.asarray(tip.apex)[:, None, None]
        - axis[:, None, None] * depth[None, :, None]
        + profile.radius(depth)[None, :, None] * ring[:, None, :]
    ).reshape(3, -1)
    lower, upper = np.asarray(tip.lower_bound), np.asarray(tip.upper_bound)
    tolerance = 1e-12 * _scale(tip)
    assert np.all(surface.min(axis=1) >= lower - tolerance)
    assert np.all(surface.max(axis=1) <= upper + tolerance)
    np.testing.assert_allclose(surface.min(axis=1), lower, atol=1e-4 * _scale(tip))
    np.testing.assert_allclose(surface.max(axis=1), upper, atol=1e-4 * _scale(tip))


def test_hyperbola_geometry_and_facing_plane():
    tip = EmitterTip((0, 0, 0), (0, 0, 1.0), 0.1, 30.0)
    slope = np.tan(np.radians(30.0))
    assert tip.plane_distance == pytest.approx(0.1 / slope**2)
    assert tip.base_radius == pytest.approx(
        slope * np.sqrt(1.0 + 2 * tip.plane_distance)
    )
    # the curvature at the apex: rho^2 ~ 2 R u
    u = 1e-7
    assert tip._profile.radius(u) ** 2 / (2 * u) == pytest.approx(0.1, rel=1e-5)
    # far from the apex the surface approaches the cone of the half-angle
    assert np.degrees(np.arctan(tip._profile.radius(1e6) / 1e6)) == pytest.approx(
        30.0, rel=1e-5
    )
    facing = EmitterTip.facing_plane((0, 0, 0), (0, 0, 1e-3), 15e-6, 1e-3)
    assert facing.plane_distance == pytest.approx(1e-3)
    assert facing.apex_radius == 15e-6
    assert np.tan(np.radians(facing.half_angle)) ** 2 == pytest.approx(15e-3)
    flat = EmitterTip2D.facing_plane(0, 0.0, 0.0, 1e-3, 15e-6, 2e-4)
    assert flat.plane_distance == pytest.approx(2e-4)


def test_constructor_checks_copy_and_transforms():
    with pytest.raises(ValueError):
        EmitterTip((0, 0, 0), (0, 0, 1), 0.0, 30.0)
    with pytest.raises(ValueError):
        EmitterTip((0, 0, 0), (0, 0, 1), 0.1, 90.0)
    with pytest.raises(ValueError):
        EmitterTip((0, 0, 0), (0, 0, 0), 0.1, 30.0)
    with pytest.raises(ValueError):
        EmitterTip.facing_plane((0, 0, 0), (0, 0, 1), 0.1, -1.0)
    with pytest.raises(ValueError):
        EmitterTip2D(2, 0.0, 0.0, 1.0, 0.1, 30.0)
    with pytest.raises(ValueError):
        EmitterTip2D(0, 0.0, 1.0, 1.0, 0.1, 30.0)

    tip = EmitterTip((0, 0, 0), (0, 0, 1), 0.1, 30.0, bc=2.0)
    twin = tip.copy()
    assert twin.base == tip.base and twin.apex == tip.apex
    assert twin.apex_radius == tip.apex_radius and twin.half_angle == tip.half_angle
    assert twin._bc == 2.0
    points = RNG.uniform(-1, 1.5, (3, 500))
    twin.translate((0.5, 0.0, -0.25))
    np.testing.assert_allclose(
        twin.level_set(points + np.array([[0.5], [0.0], [-0.25]])),
        tip.level_set(points),
    )
    assert twin.upper_bound[2] == pytest.approx(0.75)
    twin.mirror(2, 0.0)
    assert twin.apex == pytest.approx((0.5, 0.0, -0.75))
    hollow = EmitterTip((0, 0, 0), (0, 0, 1), 0.1, 30.0, inverted=True)
    np.testing.assert_allclose(hollow.level_set(points), -tip.level_set(points))
    np.testing.assert_array_equal(
        hollow.contains_points(points), ~tip.contains_points(points)
    )


@pytest.mark.parametrize("name", SLICES)
def test_slice_level_set_is_the_exact_distance(name):
    spatial = pytest.importorskip("scipy.spatial")
    tip = SLICES[name]
    loop = tip.outlines(max_spacing=2e-5 * _scale(tip))[0]
    points, _ = _box_points(tip, 4000, pad=0.4 * _scale(tip))
    reference, _ = spatial.cKDTree(loop.T).query(points.T)
    values = tip.level_set(points)
    inside = tip.contains_points(points)
    np.testing.assert_array_equal(values < 0, inside)
    assert np.all(np.abs(values) <= reference + 1e-12)
    assert np.all(reference - np.abs(values) <= 2e-5 * _scale(tip))
    np.testing.assert_allclose(tip.level_set(loop), 0.0, atol=1e-12 * _scale(tip))
    for point in points[:, :20].T:
        assert tip.contains(point) == bool(tip.contains_points(point[:, None])[0])


def test_slice_is_the_section_of_the_solid():
    solid = EmitterTip((0, 0, 0.0), (0, 0, 1.0), 0.1, 30.0)
    flat = EmitterTip2D(1, 0.0, 0.0, 1.0, 0.1, 30.0)
    points = RNG.uniform(-1.0, 1.5, (2, 5000))
    section = np.vstack((points[0], np.zeros(5000), points[1]))
    np.testing.assert_allclose(flat.level_set(points), solid.level_set(section))
    np.testing.assert_array_equal(
        flat.contains_points(points), solid.contains_points(section)
    )


@pytest.mark.parametrize("name", SLICES)
def test_slice_area_bounds_and_outline(name):
    tip = SLICES[name]
    n = 400_000
    points, box_area = _box_points(tip, n, pad=0.0)
    fraction = float(np.mean(tip.contains_points(points)))
    sigma = box_area * np.sqrt(fraction * (1 - fraction) / n)
    assert fraction * box_area == pytest.approx(tip.area(), abs=4 * sigma)
    loop = tip.outlines(max_spacing=1e-3)[0]
    np.testing.assert_allclose(loop.min(axis=1), tip.lower_bound, atol=1e-12)
    np.testing.assert_allclose(loop.max(axis=1), tip.upper_bound, atol=1e-12)
    steps = np.linalg.norm(np.diff(loop, axis=1, append=loop[:, :1]), axis=0)
    assert np.all(steps <= 1e-3 * (1 + 1e-9))
    x, y = loop
    assert 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0
    shoelace = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    assert shoelace == pytest.approx(tip.area(), rel=1e-5)
    default = tip.outlines()[0]
    assert default.shape == (2, 129)
    graded = tip.outlines(max_spacing=lambda p: np.full(p.shape[1], 0.01))[0]
    assert graded.shape[1] > 2 * tip.base_radius / 0.01


def test_slice_transforms_and_copy():
    tip = EmitterTip2D(0, 0.1, 0.0, 1.0, 0.1, 30.0, bc=1.0)
    points = RNG.uniform(-1.0, 1.5, (2, 500))
    twin = tip.copy()
    assert (twin.position, twin.base, twin.apex) == (0.1, 0.0, 1.0)
    assert twin._bc == 1.0 and twin.half_angle == 30.0 and twin.apex_radius == 0.1
    twin.translate((0.5, -0.2))
    assert (twin.position, twin.base, twin.apex) == pytest.approx((-0.1, 0.5, 1.5))
    np.testing.assert_allclose(
        twin.level_set(points + np.array([[0.5], [-0.2]])), tip.level_set(points)
    )
    twin.mirror(0, 0.0)
    assert (twin.base, twin.apex) == pytest.approx((-0.5, -1.5))
    twin.mirror(1, 0.0)
    assert twin.position == pytest.approx(0.1)
    with pytest.raises(ValueError):
        twin.mirror(2, 0.0)
    mirrored = -(points + np.array([[0.5], [-0.2]]))
    np.testing.assert_allclose(twin.level_set(mirrored), tip.level_set(points))
    hollow = EmitterTip2D(0, 0.1, 0.0, 1.0, 0.1, 30.0, inverted=True)
    np.testing.assert_allclose(hollow.level_set(points), -tip.level_set(points))


def test_node_mask_on_an_axisymmetric_grid():
    """The ``(x, r)`` profile marks the same nodes as the solid on the r = y plane."""
    flat = EmitterTip2D(0, 0.0, 0.0, 1.0, 0.1, 30.0)
    solid = EmitterTip((0.0, 0, 0), (1.0, 0, 0), 0.1, 30.0)
    grid = Grid(2, [-0.5, 0.0], [1.5, 1.0], [81, 41])
    mask = flat.node_mask(grid)
    x, r = np.meshgrid(
        np.linspace(-0.5, 1.5, 81), np.linspace(0.0, 1.0, 41), indexing="ij"
    )
    section = np.vstack((x.ravel(), r.ravel(), np.zeros(x.size)))
    expected = np.asarray(solid.contains_points(section)).reshape(mask.shape)
    np.testing.assert_array_equal(mask, expected)
    assert mask.any()
