"""Permanent magnets: B and the vector potential against closed forms, quadrature and curl."""

from __future__ import annotations

import sys
import textwrap

import cunumpy as xp
import numpy as np
import pytest

from simgeometry import Cuboid, Cylinder, Polygon, Rectangle, Sphere, Tube
from simgeometry.magnets import Magnet, Magnets

pytest.importorskip("magpylib")
quad = pytest.importorskip("scipy.integrate").quad

OBLIQUE = (0.3, -0.7, 1.1)


def host(array) -> np.ndarray:
    return np.asarray(xp.to_numpy(array))


def shapes() -> dict:
    return {
        "cuboid": Cuboid((0.1, -0.2, 0.3), (1.0, 0.6, 1.4)),
        "cylinder": Cylinder((0.1, 0.2, -0.4), (0.5, -0.1, 0.6), 0.7),
        "tube": Tube((0.0, 0.0, -0.3), (0.0, 0.0, 0.5), 0.4, 0.9),
        "moved": Cuboid((0.2, 0.0, 0.0), (1.0, 0.6, 1.4))
        .rotated(35, axis=(1, 2, 0.5))
        .translated((0.3, 0.1, -0.2)),
        "ring": Tube((0.1, 0.0, -0.3), (0.1, 0.0, 0.5), 0.4, 0.9)
        .translated((0.3, 0.1, -0.2))
        .rotated(-50, axis=(0.3, 1, 0)),
    }


def curl(function, points, h):
    """The curl of ``function`` by central differences of the step ``h``."""
    jacobian = np.empty((3, 3, points.shape[1]))
    for k in range(3):
        step = np.zeros((3, 1))
        step[k] = h
        jacobian[k] = (
            host(function(points + step)) - host(function(points - step))
        ) / (2 * h)
    d = jacobian  # d[k, i] = dA_i / dx_k
    return np.stack([d[1, 2] - d[2, 1], d[2, 0] - d[0, 2], d[0, 1] - d[1, 0]])


def test_the_potential_on_the_rim_itself() -> None:
    # numbers without rounding: exactly on the rim, where both elliptic integrals diverge
    magnet = Magnet(Cylinder((0, 0, -1), (0, 0, 1), 0.5), OBLIQUE)
    rim = np.array([[0.5, 0, 1], [-0.5, 0, -1], [0, 0.5, 1]]).T
    potential = host(magnet.vector_potential(rim))
    near = host(magnet.vector_potential(rim * (1 + 1e-9)))
    np.testing.assert_allclose(potential, near, rtol=0, atol=1e-7)
    assert np.abs(potential).max() > 0.05


def on_axis(z, radius, half, remanence):
    """The closed form of B_z on the axis of an axially magnetized cylinder."""
    above, below = z + half, z - half
    return (
        0.5
        * remanence
        * (above / np.hypot(above, radius) - below / np.hypot(below, radius))
    )


def test_on_axis_field_of_a_cylinder_and_a_tube() -> None:
    z = np.linspace(-0.05, 0.05, 41)
    points = np.stack([np.full_like(z, 0.01), np.full_like(z, -0.02), z + 0.03])
    start, end = (0.01, -0.02, 0.026), (0.01, -0.02, 0.034)
    disc = Magnet(Cylinder(start, end, 0.006), (0, 0, 1.3))
    expected = on_axis(z, 0.006, 0.004, 1.3)
    field = host(disc.magnetic_field(points))
    np.testing.assert_allclose(field[2], expected, rtol=1e-6, atol=0)
    np.testing.assert_allclose(field[:2], 0, atol=1e-15)

    ring = Magnet(Tube(start, end, 0.002, 0.006), (0, 0, 1.3))
    expected = expected - on_axis(z, 0.002, 0.004, 1.3)
    np.testing.assert_allclose(
        host(ring.magnetic_field(points))[2], expected, rtol=1e-6, atol=0
    )


@pytest.mark.parametrize("name", list(shapes()))
def test_the_far_field_is_a_dipole(name) -> None:
    shape = shapes()[name]
    magnet = Magnet(shape, OBLIQUE)
    if name in ("moved", "ring"):
        source = shape.source.source
        volume = source.volume()
        local = np.reshape(source.midpoint, (3, 1))
        inner = shape.source
        centre = shape.matrix @ (inner.matrix @ local + inner.offset[:, None])
        centre += shape.offset[:, None]
    else:
        volume, centre = shape.volume(), np.reshape(shape.midpoint, (3, 1))
    moment = volume * np.asarray(OBLIQUE)[:, None] / (4 * np.pi)
    rng = np.random.default_rng(1)
    n = rng.normal(size=(3, 20))
    n /= np.linalg.norm(n, axis=0)
    errors = []
    for r in (10.0, 20.0, 40.0):
        points = centre + r * n
        b = (3 * n * np.sum(n * moment, axis=0) - moment) / r**3
        a = np.cross(moment, n, axis=0) / r**2
        errors.append(
            [
                np.abs(host(magnet.magnetic_field(points)) - b).max() * r**3,
                np.abs(host(magnet.vector_potential(points)) - a).max() * r**2,
            ]
        )
    errors = np.array(errors) / np.linalg.norm(moment)
    assert np.all(errors[0] < 0.1)
    order = np.log2(errors[:-1] / errors[1:])
    np.testing.assert_allclose(order, 2, atol=0.1)


@pytest.mark.parametrize("name", list(shapes()))
def test_the_curl_of_the_potential_is_the_field(name) -> None:
    shape = shapes()[name]
    magnet = Magnet(shape, OBLIQUE)
    rng = np.random.default_rng(2)
    points = rng.uniform(-1.2, 1.4, (3, 4000))
    # away from the surface, where B jumps
    points = points[:, np.abs(host(shape.level_set(points))) > 0.1]
    inside = host(shape.contains_points(points))
    assert inside.sum() > 20 and (~inside).sum() > 20
    field = host(magnet.magnetic_field(points))
    errors = []
    for h in (0.04, 0.02, 0.01):
        error = np.abs(curl(magnet.vector_potential, points, h) - field)
        errors.append([error[:, inside].max(), error[:, ~inside].max()])
    errors = np.array(errors)
    assert np.all(errors[-1] < 2e-2)
    order = np.log2(errors[:-1] / errors[1:])
    assert np.all(order > 1.7), order
    # the best that differences reach, to see a small constant error too
    best = np.abs(curl(magnet.vector_potential, points, 1e-4) - field).max()
    assert best < 1e-5


def surface_integral(shape, polarization, point):
    """``J x G / 4 pi`` by nested adaptive quadrature over the surface of the shape."""
    options = {"epsabs": 1e-12, "epsrel": 1e-12, "limit": 200}
    p = np.asarray(point, float)
    g = np.zeros(3)
    if isinstance(shape, Cuboid):
        lower, upper = (np.asarray(b, float) for b in shape._box_bounds())
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3
            for sign, w in ((1, upper[k] - p[k]), (-1, lower[k] - p[k])):
                # the inner integral of 1/R in closed form, the outer one numerical
                def line(u, w=w, i=i, j=j):
                    d = np.hypot(u - p[i], w)
                    return np.arcsinh((upper[j] - p[j]) / d) - np.arcsinh(
                        (lower[j] - p[j]) / d
                    )

                g[k] += sign * quad(line, lower[i], upper[i], **options)[0]
    else:
        relative = p - shape.start
        length, radii = (
            shape.length,
            ((1, shape.outer_radius), (-1, shape.inner_radius)),
        )
        rho, angle = np.hypot(*relative[:2]), np.arctan2(relative[1], relative[0])
        for sign, a in radii:

            def side(phi, a=a):
                d = np.sqrt(rho**2 + a**2 - 2 * a * rho * np.cos(phi))
                z = relative[2]
                return np.cos(phi) * (np.arcsinh(z / d) - np.arcsinh((z - length) / d))

            radial = sign * 2 * a * quad(side, 0, np.pi, **options)[0]
            g += radial * np.array([np.cos(angle), np.sin(angle), 0.0])
            for end, zeta in ((1, relative[2] - length), (-1, relative[2])):

                def ring(s, zeta=zeta):
                    from scipy.special import ellipk

                    far2 = (rho + s) ** 2 + zeta**2
                    return 4 * s * ellipk(4 * rho * s / far2) / np.sqrt(far2)

                g[2] += sign * end * quad(ring, 0, a, **options)[0]
    return np.cross(polarization, g) / (4 * np.pi)


@pytest.mark.parametrize("name", ["cuboid", "tube"])
def test_the_potential_against_quadrature(name) -> None:
    shape = shapes()[name]
    points = np.random.default_rng(3).uniform(-1.1, 1.3, (3, 25))
    potential = host(Magnet(shape, OBLIQUE).vector_potential(points))
    expected = np.array([surface_integral(shape, OBLIQUE, p) for p in points.T]).T
    np.testing.assert_allclose(potential, expected, rtol=0, atol=1e-9)
    assert np.abs(expected).max() > 0.05


def special_points(name):
    """Points on faces, edges, corners, the lines beyond the edges and the axis."""
    if name == "cuboid":
        lower, upper = np.array([-0.4, -0.5, -0.4]), np.array([0.6, 0.1, 1.0])
        ticks = [
            (2 * a - b, a, 0.7 * a + 0.3 * b, 0.5 * (a + b), b, 2 * b - a)
            for a, b in zip(lower, upper)
        ]
        return np.stack([c.ravel() for c in np.meshgrid(*ticks)])
    rho = (0.0, 0.2, 0.4, 0.6, 0.9, 1.5)
    z = (-1.0, -0.3, 0.1, 0.5, 1.0)
    x = [
        (r * c, r * s, h)
        for r in rho
        for h in z
        for c, s in ((1, 0), (0, -1), (0.6, 0.8))
    ]
    return np.array(x).T


@pytest.mark.parametrize("name", ["cuboid", "tube"])
def test_the_potential_is_continuous_on_the_surface(name) -> None:
    magnet = Magnet(shapes()[name], OBLIQUE)
    points = special_points(name)
    potential = host(magnet.vector_potential(points))
    assert np.all(np.isfinite(potential))
    rng = np.random.default_rng(4)
    for _ in range(5):
        near = points + 1e-9 * rng.uniform(-1, 1, points.shape)
        np.testing.assert_allclose(
            host(magnet.vector_potential(near)), potential, rtol=0, atol=1e-7
        )


@pytest.mark.parametrize("name", ["cuboid", "tube"])
def test_the_field_on_the_surface_is_the_value_just_inside(name) -> None:
    shape = shapes()[name]
    magnet = Magnet(shape, OBLIQUE)
    if name == "cuboid":
        # a point of every face, and the same points moved into the magnet
        centre, half = np.array([[0.1], [-0.2], [0.3]]), np.array([0.5, 0.3, 0.7])
        faces = np.concatenate([np.diag(half), -np.diag(half)], axis=1) * 1.0
        shift = 0.2 * half[:, None] * (faces == 0)
        on, inner = centre + faces + shift, centre + (1 - 1e-6) * faces + shift
    else:
        # the outer side, the bore, the top and the bottom
        on = np.array([[0.9, 0, 0.1], [0, 0.4, 0.1], [0.6, 0, 0.5], [0, 0.6, -0.3]]).T
        inner = on + 1e-6 * np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]]).T
    field = host(magnet.magnetic_field(on))
    np.testing.assert_allclose(
        field, host(magnet.magnetic_field(inner)), rtol=0, atol=2e-5
    )
    outer = host(magnet.magnetic_field(2 * on - inner))
    assert np.all(np.abs(field - outer).max(axis=0) > 0.05)

    everywhere = host(magnet.magnetic_field(special_points(name)))
    assert np.all(np.isfinite(everywhere))
    assert np.abs(everywhere).max() < 20
    with np.errstate(divide="raise", invalid="raise"):
        middle = host(magnet.vector_potential(np.reshape(shape.midpoint, (3, 1))))
    np.testing.assert_allclose(middle, 0, atol=1e-15)


def test_the_field_on_an_edge_is_taken_just_inside() -> None:
    import magpylib

    # a plate: the distance goes with the longest side, or magpylib gives NaN on its long edges
    plate = Magnet(Cuboid((0, 0, 0), (20, 10, 0.1)), OBLIQUE)
    source = magpylib.magnet.Cuboid(dimension=(20, 10, 0.1), polarization=OBLIQUE)
    d = 1e-5
    for on, at in [
        ((10, 0.1, 0.05), (10 - d, 0.1, 0.05 - d)),
        ((10, -5, 0.01), (10 - d, -5 + d, 0.01)),
        ((-3, 5 + 4e-6, -0.05), (-3, 5 - d, -0.05 + d)),
        ((10, 5, 0.05), (10 - d, 5 - d, 0.05 - d)),
    ]:
        field = host(plate.magnetic_field(np.reshape(on, (3, 1))))
        np.testing.assert_allclose(field[:, 0], source.getB(at), rtol=0, atol=1e-9)
        assert np.abs(field).max() > 0.5

    # a foil, thinner than that distance
    foil = Magnet(Cuboid((0, 0, 0), (2, 2, 1e-6)), OBLIQUE)
    source = magpylib.magnet.Cuboid(dimension=(2, 2, 1e-6), polarization=OBLIQUE)
    field = host(foil.magnetic_field([[1.0], [0.1], [5e-7]]))
    near = source.getB((1 - 1e-6, 0.1, 5e-7 * 0.99))
    np.testing.assert_allclose(field[:, 0], near, rtol=0, atol=1e-6)

    # a ring: on the outer rim, and on the rim of the bore, whose inside is the other side
    ring = Magnet(Tube((0, 0, -1), (0, 0, 1), 0.5, 2.0), (0, 0, 1.0))
    for rho, at in ((2.0, 2.0 - 3e-6), (0.5, 0.5 + 1e-6)):
        field = host(ring.magnetic_field([[rho], [0.0], [1.0]]))
        near = host(ring.magnetic_field([[at], [0.0], [1.0 - 1.5e-6]]))
        np.testing.assert_allclose(field, near, rtol=0, atol=0.1)
        assert np.abs(field[0]) > 1.5


def test_inside_it_is_b_and_not_h() -> None:
    # a long magnet along its polarization: B tends to J, mu_0 H to zero
    rod = Magnet(Cylinder((0, 0, -50), (0, 0, 50), 0.5), (0, 0, 1.2))
    np.testing.assert_allclose(
        host(rod.magnetic_field(np.zeros((3, 1)))), [[0], [0], [1.2]], atol=1e-3
    )
    # a thin plate across it: B tends to zero, mu_0 H to -J
    plate = Magnet(Cuboid((0, 0, 0), (100, 100, 0.1)), (0, 0, 1.2))
    np.testing.assert_allclose(
        host(plate.magnetic_field(np.zeros((3, 1)))), 0, atol=2e-3
    )


def test_a_rotated_magnet_has_the_rotated_field() -> None:
    bar = Cuboid((0.2, 0.0, 0.1), (1.0, 0.6, 1.4))
    turned = bar.rotated(40, axis=(1, 1, 0)).translated((0.1, 0.2, 0.3))
    q, shift = turned.source.matrix, turned.offset[:, None]
    points = np.random.default_rng(5).uniform(-2, 2, (3, 50))
    source, image = Magnet(bar, OBLIQUE), Magnet(turned, q @ np.asarray(OBLIQUE))
    for quantity in ("magnetic_field", "vector_potential"):
        expected = q @ host(getattr(source, quantity)(points))
        actual = host(getattr(image, quantity)(q @ points + shift))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13)


def test_a_shape_rotated_twice() -> None:
    # rotations about different axes do not commute; against the moved field, one at a time
    bar = Cuboid((0.2, 0.0, 0.1), (1.0, 0.6, 1.4))
    first = bar.rotated(40, axis=(1, 1, 0))
    second = first.rotated(70, axis=(0, 0, 1)).translated((0.1, 0.2, 0.3))
    q = second.source.matrix @ first.matrix
    points = np.random.default_rng(8).uniform(-2, 2, (3, 50))
    source, image = Magnet(bar, OBLIQUE), Magnet(second, q @ np.asarray(OBLIQUE))
    for quantity in ("magnetic_field", "vector_potential"):
        expected = q @ host(getattr(source, quantity)(points))
        moved = q @ points + second.offset[:, None]
        actual = host(getattr(image, quantity)(moved))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13)


def far_reference(shape, points):
    """B and A far away: the dipoles of a Gauss quadrature over the volume of the shape."""
    x, w = np.polynomial.legendre.leggauss(4)
    if isinstance(shape, Cuboid):
        half = 0.5 * host(shape.side_lengths)
        nodes = np.stack([c.ravel() for c in np.meshgrid(*(h * x for h in half))])
        weights = np.prod([c.ravel() for c in np.meshgrid(*(h * w for h in half))], 0)
    else:
        inner = getattr(shape, "inner_radius", 0.0)
        outer = shape.outer_radius if inner else shape.radius
        rho = 0.5 * (outer + inner) + 0.5 * (outer - inner) * x
        phi = 2 * np.pi * np.arange(8) / 8
        grid = np.meshgrid(rho, phi, 0.5 * shape.length * x, indexing="ij")
        r, f, z = (c.ravel() for c in grid)
        weights = np.einsum("i,j,k->ijk", w * rho, np.ones(8), w).ravel()
        weights *= np.pi / 16 * (outer - inner) * shape.length
        axis = np.asarray(shape.axis)
        first = np.cross(axis, (1.0, 0.3, 0.0))
        first /= np.linalg.norm(first)
        frame = np.stack([first, np.cross(axis, first), axis], axis=1)
        nodes = frame @ np.stack([r * np.cos(f), r * np.sin(f), z])
    np.testing.assert_allclose(weights.sum(), shape.volume(), rtol=1e-12)
    j = np.asarray(OBLIQUE)
    d = points[:, :, None] - nodes[:, None, :]
    distance = np.linalg.norm(d, axis=0)
    n = d / distance
    b = 3 * n * np.einsum("i,ijk->jk", j, n) - j[:, None, None]
    a = np.cross(j, n, axisb=0, axisc=0)
    return (
        np.sum(weights * b / distance**3, axis=-1) / (4 * np.pi),
        np.sum(weights * a / distance**2, axis=-1) / (4 * np.pi),
    )


# each centred in the origin, with half the diagonal of its box (of its own axes)
FAR_SHAPES = {
    "cube": (Cuboid((0, 0, 0), (1, 1, 1)), 0.866),
    "cuboid": (Cuboid((0, 0, 0), (1.0, 0.6, 1.4)), 0.911),
    "plate": (Cuboid((0, 0, 0), (1, 1, 0.05)), 0.708),
    "disc": (Cylinder((0, 0, -0.05), (0, 0, 0.05), 1.0), 1.0),
    "rod": (Cylinder((-1, -2, -2), (1, 2, 2), 0.3), 3.015),
    "tube": (Tube((0, 0, -0.25), (0, 0, 0.25), 0.8, 1.0), 1.031),
    "thin ring": (Tube((0, 0, -0.01), (0, 0, 0.01), 0.99, 1.0), 1.0),
}


@pytest.mark.parametrize("name", list(FAR_SHAPES))
def test_the_error_on_both_sides_of_the_change_to_the_series(name) -> None:
    shape, half_diagonal = FAR_SHAPES[name]
    tolerance = 1e-5 if name == "thin ring" else 2e-6
    magnet = Magnet(shape, OBLIQUE)
    directions = np.random.default_rng(9).normal(size=(3, 60))
    directions[:, :4] = np.array([[1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]]).T
    directions /= np.linalg.norm(directions, axis=0)
    for distance in (30, 49, 51, 70, 150, 3000):
        points = distance * half_diagonal * directions
        reference = far_reference(shape, points)
        for quantity, expected in zip(
            ("magnetic_field", "vector_potential"), reference
        ):
            error = host(getattr(magnet, quantity)(points)) - expected
            # A vanishes along the polarization: relative to the largest of all directions
            scale = np.linalg.norm(expected, axis=0).max()
            assert np.linalg.norm(error, axis=0).max() < tolerance * scale, distance


@pytest.mark.parametrize("name", ["cuboid", "cylinder", "tube"])
def test_very_far_away_it_is_a_dipole(name) -> None:
    shape = shapes()[name]
    magnet = Magnet(shape, OBLIQUE)
    direction = np.array([[2.0], [-1.0], [2.0]]) / 3
    moment = shape.volume() * np.reshape(OBLIQUE, (3, 1)) / (4 * np.pi)
    b = 3 * direction * np.sum(direction * moment) - moment
    a = np.cross(moment, direction, axis=0)
    centre = np.reshape(shape.midpoint, (3, 1))
    # beyond about 1e154 magpylib would never return
    for r in (1e5, 1e30, 1e90, 1e160, 1e300):
        points = centre + r * direction
        field = host(magnet.magnetic_field(points))
        potential = host(magnet.vector_potential(points))
        np.testing.assert_allclose(field, b / r / r / r, rtol=1e-8, atol=1e-300)
        np.testing.assert_allclose(potential, a / r / r, rtol=1e-8, atol=1e-300)


def test_magnets_add_up() -> None:
    a, b = (Magnet(shapes()[n], OBLIQUE) for n in ("cuboid", "tube"))
    both = Magnets([a, b])
    points = np.random.default_rng(6).uniform(-1, 1, (3, 10))
    for quantity in ("magnetic_field", "vector_potential"):
        np.testing.assert_allclose(
            host(getattr(both, quantity)(points)),
            host(getattr(a, quantity)(points)) + host(getattr(b, quantity)(points)),
            rtol=1e-12,
            atol=1e-15,
        )
    assert len(both) == 2 and both[1] is b and list(both) == [a, b]
    assert isinstance(both[:1], Magnets) and len(both[:1]) == 1
    assert "Magnets([Magnet(" in repr(both)


def test_no_magnet_and_no_polarization_give_zero() -> None:
    points = np.ones((3, 4))
    for magnets in (Magnets(), Magnet(shapes()["tube"], (0, 0, 0))):
        assert not host(magnets.magnetic_field(points)).any()
        assert not host(magnets.vector_potential(points)).any()


@pytest.mark.parametrize("name", ["cuboid", "tube"])
@pytest.mark.parametrize("quantity", ["magnetic_field", "vector_potential"])
def test_shapes_and_values_of_the_points(name, quantity) -> None:
    function = getattr(Magnet(shapes()[name], OBLIQUE), quantity)
    points = np.random.default_rng(7).uniform(-1, 1, (3, 5)).astype(np.float32)
    values = host(function(points))
    assert values.dtype == np.float64
    np.testing.assert_array_equal(values, host(function(points.astype(float))))
    assert host(function(np.empty((3, 0)))).shape == (3, 0)
    np.testing.assert_allclose(host(function(points[:, :1])), values[:, :1], rtol=1e-12)
    for wrong in (points.T, points[:, 0], points[:2]):
        with pytest.raises(ValueError, match="Expected points with shape"):
            function(wrong)
    broken = points.copy()
    broken[1, 2], broken[0, 4] = np.nan, np.inf
    result = host(function(broken))
    np.testing.assert_array_equal(
        np.isnan(result).all(axis=0), [False, False, True, False, True]
    )
    np.testing.assert_allclose(result[:, [0, 1, 3]], values[:, [0, 1, 3]], rtol=1e-12)


@pytest.mark.parametrize(
    ("shape", "message"),
    [
        (Cuboid((0, 0, 0), (1, 1, 1), fillet=0.1), "fillet"),
        (Tube((0, 0, 0), (0, 0, 1), 0.5, 1, fillet=0.1), "fillet"),
        (Cylinder((0, 0, 0), (0, 0, 1), 1, inverted=True), "inverted"),
        (Cuboid((0, 0, 0), (1, 1, 1)).scaled(2.0), "scaled"),
        (Cylinder((0, 0, 0), (0, 0, 1), 1).scaled((1, 2, 1)), "scaled"),
        (
            Cuboid((0, 0, 0), (1, 1, 1)).transformed([[1, 1, 0], [0, 1, 0], [0, 0, 1]]),
            "sheared",
        ),
        (Cuboid((0, 0, 0), (1, 1, 0)), "positive"),
        (Sphere((0, 0, 0), 1), "not a Sphere"),
        (Cuboid((0, 0, 0), (1, 1, 1)) - Sphere((0, 0, 0), 0.2), "not a BooleanShape"),
        (Rectangle((0, 0), (1, 1)).rotated(30), "not a TransformedShape"),
        (Polygon([(0, 0), (1, 0), (0, 1)]), "not a Polygon"),
    ],
)
def test_shapes_that_are_no_magnets(shape, message) -> None:
    with pytest.raises(ValueError, match=message):
        Magnet(shape, (0, 0, 1))


@pytest.mark.parametrize("bad", [(0, 1), (0, 0, np.nan), 1.2, (np.inf, 0, 0)])
def test_a_polarization_is_a_finite_vector(bad) -> None:
    with pytest.raises(ValueError, match="polarization must be a finite 3-vector"):
        Magnet(Cuboid((0, 0, 0), (1, 1, 1)), bad)


def test_magnets_take_only_magnets() -> None:
    with pytest.raises(TypeError, match="Expected a Magnet, got Cuboid"):
        Magnets([Cuboid((0, 0, 0), (1, 1, 1))])


def test_a_magnet_keeps_its_shape_and_polarization() -> None:
    shape, polarization = Cuboid((0, 0, 0), (1, 1, 1)), np.array([0, 0, 1.0])
    magnet = Magnet(shape, polarization)
    points = np.array([[0.2], [0.3], [2.0]])
    before = host(magnet.magnetic_field(points))
    shape.translate((0, 0, 1))
    polarization[2] = 5
    np.testing.assert_array_equal(host(magnet.magnetic_field(points)), before)
    np.testing.assert_allclose(host(magnet.shape.midpoint), 0)


def test_a_missing_package_names_the_extra(monkeypatch) -> None:
    points = np.ones((3, 1))
    cuboid, tube = (Magnet(shapes()[n], OBLIQUE) for n in ("cuboid", "tube"))
    monkeypatch.setitem(sys.modules, "magpylib", None)
    monkeypatch.setitem(sys.modules, "scipy.special", None)
    with pytest.raises(ImportError, match=r"needs magpylib.*simgeometry\[magnets\]"):
        cuboid.magnetic_field(points)
    with pytest.raises(ImportError, match="needs magpylib"):
        cuboid.magnetic_field(1e6 * points)
    with pytest.raises(ImportError, match=r"needs scipy.*simgeometry\[magnets\]"):
        tube.vector_potential(points)
    assert np.all(np.isfinite(host(cuboid.vector_potential(points))))


def test_points_on_a_gpu_come_back_on_it() -> None:
    kernel_testing = pytest.importorskip("cunumpy.kernel_testing")
    result = kernel_testing.run_in_fake_cupy_subprocess(
        textwrap.dedent(
            """
            import cunumpy as xp
            import numpy as np

            from simgeometry import Cuboid, Tube
            from simgeometry.magnets import Magnet, Magnets

            with xp.use_backend("cupy", strict=True):
                magnets = Magnets(
                    [
                        Magnet(Cuboid((0, 0, 0), (1, 1, 1)), (0, 0, 1)),
                        Magnet(Tube((0, 0, 0), (0, 0, 1), 0.5, 1), (0, 1, 1)),
                    ]
                )
                points = xp.asarray(np.random.default_rng(0).uniform(-1, 1, (3, 5)))
                for quantity in ("magnetic_field", "vector_potential"):
                    values = getattr(magnets, quantity)(points)
                    assert not isinstance(values, np.ndarray), type(values)
                    assert np.all(np.isfinite(xp.to_numpy(values)))
            """
        ),
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
