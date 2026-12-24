r"""Permanent magnets: their magnetic field and vector potential at points.

A `Magnet` is one of simgeometry's solids with a uniform polarization; `Magnets` adds up the
fields of several. Lengths are in metres, the polarization and B in tesla, A in T m. The field
comes from `magpylib <https://magpylib.readthedocs.io>`_ (``simgeometry[magnets]``), the vector
potential, which magpylib does not have, from the closed forms below.

A circulation of A along the edges of a grid gives a field on its faces whose discrete
divergence is zero, which a table of B does not.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence

import cunumpy as xp
import numpy as np
import scope_profiler as sp
from methodcard import Rule, method

from simgeometry._profiling import _PROFILE_TAGS
from simgeometry._types import Array, BoundsLike
from simgeometry.objects import Cuboid, Cylinder, Tube
from simgeometry.objects.axisymmetric import _vector
from simgeometry.operations import TransformedShape
from simgeometry.shapes import Shape, _component_major

#: A point closer to a face than this fraction of the half size is moved that far inside.
_FACE = 1e-8
#: The same next to an edge, where magpylib's cuboid has too few digits left at 1e-7 (NaN at
#: 1e-8); of the longest half side for a cuboid, since the digits go with the edge's length.
_EDGE = 1e-6
#: Beyond this many half diagonals of its box a magnet is the first two terms of its multipole
#: series: the closed forms lose digits as the cube of the distance, the series gains them as its
#: fourth power. Beyond about 1e154 magpylib's elliptic integral would not even return.
_FAR = 50.0


def _needs(package: str) -> ImportError:
    return ImportError(
        f"The field of a magnet needs {package}: uv pip install 'simgeometry[magnets]'"
    )


def _magpylib():
    try:
        import magpylib
    except ImportError as exc:
        raise _needs("magpylib") from exc
    return magpylib


def _off_surface(
    distances: Sequence[np.ndarray],
    sizes: Sequence[float],
    edges: Sequence[float],
    sides: Sequence[int],
) -> list[np.ndarray]:
    """Move the points on the surface ``distance == size`` slightly to one side of it.

    One entry per pair of faces (or curved side): the distance from the middle, that of the
    face, how far to stay away from an edge, and the side to go to (-1 below, 1 above). An edge
    is where two distances are close to their faces.
    """
    gaps = [np.abs(d - size) for d, size in zip(distances, sizes)]
    on_edge = sum((gap <= edge).astype(int) for gap, edge in zip(gaps, edges)) > 1
    moved = []
    for d, size, edge, side, gap in zip(distances, sizes, edges, sides, gaps):
        d = np.where(gap <= _FACE * size, size * (1 + side * _FACE), d)
        moved.append(np.where(on_edge & (gap <= edge), size + side * edge, d))
    return moved


def _rectangle_potential(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
    r"""The antiderivative of ``1/R`` over ``u`` and ``v``, less what a corner sum cancels.

    ``asinh`` keeps the digits that ``log(v + R)`` loses for negative ``v``. Each product has the
    limit zero where its logarithm diverges.
    """
    uw, vw = np.hypot(u, w), np.hypot(v, w)
    with np.errstate(divide="ignore", invalid="ignore"):
        first = np.where(uw > 0, u * np.arcsinh(v / uw), 0.0)
        second = np.where(vw > 0, v * np.arcsinh(u / vw), 0.0)
    w = np.abs(w)
    return first + second - w * np.arctan2(u * v, w * np.hypot(uw, v))


def _cuboid_surface_integral(points: np.ndarray, half: np.ndarray) -> np.ndarray:
    """``G``, the integral of ``n / R`` over the faces of a centred cuboid."""
    result = np.zeros_like(points)
    offsets = [(points[k] + half[k], points[k] - half[k]) for k in range(3)]
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        for a, w in enumerate(offsets[k]):
            for b, u in enumerate(offsets[i]):
                for c, v in enumerate(offsets[j]):
                    # the face at +half (a = 1) counts positive; u, v upper minus lower
                    sign = (-1) ** (a + b + c + 1)
                    result[k] += sign * _rectangle_potential(u, v, w)
    return result


def _disc_potential(rho: np.ndarray, zeta: np.ndarray, radius: float) -> np.ndarray:
    """The integral of ``1 / R`` over a disc, at ``rho`` off its axis and ``zeta`` above it."""
    from scipy.special import ellipe, ellipkm1, elliprj

    outer2 = (rho + radius) ** 2
    far2 = outer2 + zeta**2
    m = np.minimum(4 * radius * rho / far2, 1.0)  # rounding may exceed 1 on the rim
    m1 = ((rho - radius) ** 2 + zeta**2) / far2
    n = 4 * radius * rho / outer2
    n1 = (rho - radius) ** 2 / outer2
    far = np.sqrt(far2)
    on_rim = n1 == 0
    # the last term jumps at rho = radius as the solid angle below it does; there it is zero
    m1_safe, n1_safe = np.where(on_rim, 1.0, m1), np.where(on_rim, 1.0, n1)
    k = ellipkm1(m1_safe)
    pi_n = k + n / 3 * elliprj(0.0, m1_safe, 1.0, n1_safe)
    last = np.where(
        on_rim,
        0.0,
        (radius - rho) * (radius + rho) / far * (k + zeta**2 / outer2 * pi_n),
    )
    turns = np.where(on_rim, 0.5, np.where(rho < radius, 1.0, 0.0))
    return 2 * (far * ellipe(m) + last - np.pi * turns * np.abs(zeta))


def _side_integral(rho: np.ndarray, zeta: np.ndarray, radius: float) -> np.ndarray:
    """The radial component of ``G`` of a cylinder's side, one end's antiderivative."""
    from scipy.special import elliprd, elliprj

    outer2 = (rho + radius) ** 2
    far2 = outer2 + zeta**2
    m1 = ((rho - radius) ** 2 + zeta**2) / far2
    n1 = (rho - radius) ** 2 / outer2
    on_side = n1 == 0
    m1 = np.where(zeta == 0, 1.0, m1)  # the result is zero there, also on the rim
    n1_safe = np.where(on_side, 1.0, n1)
    third = np.where(on_side, 0.0, n1 * elliprj(0.0, m1, 1.0, n1_safe))
    value = zeta / np.sqrt(far2) * (elliprd(0.0, m1, 1.0) - third)
    return 4 * radius / 3 * value


def _cylinder_surface_integral(
    points: np.ndarray, radius: float, half_length: float
) -> np.ndarray:
    """``G``, the integral of ``n / R`` over a centred cylinder along the third axis."""
    try:
        import scipy.special  # noqa: F401
    except ImportError as exc:
        raise _needs("scipy") from exc
    x, y, z = points
    rho = np.hypot(x, y)
    above, below = z + half_length, z - half_length
    radial = _side_integral(rho, above, radius) - _side_integral(rho, below, radius)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos, sin = (np.where(rho > 0, c / rho, 0.0) for c in (x, y))
    axial = _disc_potential(rho, below, radius) - _disc_potential(rho, above, radius)
    return np.stack([radial * cos, radial * sin, axial])


def _frame_of(axis: np.ndarray) -> np.ndarray:
    """An orthonormal basis (columns) whose third vector is the unit vector ``axis``."""
    first = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
    first /= np.linalg.norm(first)
    return np.stack([first, np.cross(axis, first), axis], axis=1)


def _magnet_rules() -> dict:
    """The SymPy rule of the potential of a rectangle (for the tests)."""
    import sympy

    u, v, w = sympy.symbols("u v w", real=True)
    potential = (
        u * sympy.asinh(v / sympy.sqrt(u**2 + w**2))
        + v * sympy.asinh(u / sympy.sqrt(v**2 + w**2))
        - w * sympy.atan(u * v / (w * sympy.sqrt(u**2 + v**2 + w**2)))
    )
    ranges = {"u": (-2.0, 2.0), "v": (-2.0, 2.0), "w": (0.1, 2.0)}
    return {
        "rectangle": Rule(
            potential,
            implementation=lambda u, v, w: float(
                _rectangle_potential(np.float64(u), np.float64(v), np.float64(w))
            ),
            ranges=ranges,
        )
    }


@method(
    equations={
        "vector_potential": r"A(p) = \frac{1}{4\pi}\, J \times G(p), \qquad G(p) = \oint_{\partial S} \frac{n}{R}\, dS, \quad R = |p - p'|",
        "field": r"B = \nabla \times A, \qquad B = \mu_0 H + J \text{ inside}, \quad B = \mu_0 H \text{ outside}",
        "rectangle": r"\int\!\!\int \frac{du\,dv}{R} = u\,\mathrm{asinh}\frac{v}{\sqrt{u^2 + w^2}} + v\,\mathrm{asinh}\frac{u}{\sqrt{v^2 + w^2}} - w \arctan\frac{u v}{w R}",
        "side": r"G_\rho = \Big[\tfrac{4 a \zeta}{3 P} \big(R_D(0, 1 - m, 1) - (1 - n)\, R_J(0, 1 - m, 1, 1 - n)\big)\Big]_{\zeta = s - L}^{s + L}",
        "ends": r"G_s = U(s - L) - U(s + L), \quad U(\zeta) = 2 P E(m) + \tfrac{2 (a^2 - \rho^2)}{P} \Big(K(m) + \tfrac{\zeta^2}{(a + \rho)^2}\, \Pi(n, m)\Big) - 2\pi |\zeta|\, \theta(a - \rho)",
    },
    assumptions=(
        r"uniform polarization $J = \mu_0 M$ (the remanence), rigid: no yoke, no demagnetization",
        r"Coulomb gauge, $A \to 0$ far away; $A$ is continuous across the surface, $B$ is not",
        r"cuboid: $G$ is the signed sum of `rectangle` over the corners of each pair of faces",
        r"cylinder of radius $a$ and half length $L$ in the frame $(s, \rho)$ of its axis: $P^2 = (a + \rho)^2 + \zeta^2$, $m = 4 a \rho / P^2$, $n = 4 a \rho / (a + \rho)^2$, Carlson's $R_D$ and $R_J$",
        "a tube is its outer cylinder less its bore",
        r"beyond 50 half diagonals $G = -\nabla \big(V / r + p^\mathsf{T} (3 Q - \mathrm{tr}\,Q)\, p / 2 r^5\big)$, $V$ the volume, $Q$ the second moments of the solid about its centre $p = 0$",
        "$B$ is computed by magpylib; on a face or an edge it is the value just inside",
    ),
    references=(
        "[Magpylib, SoftwareX 11 (2020) 100466](https://doi.org/10.1016/j.softx.2020.100466)",
        "[Carlson's elliptic integrals, DLMF 19.16](https://dlmf.nist.gov/19.16)",
    ),
    symbolic=_magnet_rules,
)
class Magnet:
    """A solid with a uniform ``polarization``, a permanent magnet.

    ``shape`` is a `Cuboid`, a `Cylinder` or a `Tube` (a ring magnet) without a fillet, or
    one of them moved by ``translated`` or ``rotated``. ``polarization`` is the remanence as a
    vector in tesla, in the frame of the points: rotating a shape does not rotate it. The
    magnet keeps a copy of the shape.

    The material is ideal: a rigid, uniform magnetization, no iron yoke, no nonlinear
    material, no radially magnetized ring. The closed forms lose digits as the cube of the distance
    over the size, so beyond 50 half diagonals of the box the first two terms of the multipole
    series take over, with a relative error below 1e-6. Before that it reaches 1e-6 for a solid
    magnet, 1e-5 for a ring with a wall of 1 % of its radius and 3e-4 for one of 0.1 %.

    Example
    -------
    An NdFeB disc of 10 mm diameter, 5 mm thick, magnetized along z, and B 1 cm above it::

        disc = Magnet(Cylinder((0, 0, 0), (0, 0, 5e-3), 5e-3), (0, 0, 1.3))
        disc.magnetic_field([[0.0], [0.0], [15e-3]])
    """

    def __init__(self, shape: Shape, polarization: BoundsLike) -> None:
        self.polarization = _vector(polarization, "polarization").copy()
        self.shape = shape.copy() if hasattr(shape, "copy") else shape
        rotation, offset = np.eye(3), np.zeros(3)
        while isinstance(shape, TransformedShape):
            matrix = shape.matrix
            if shape.ndim != 3:
                break
            offset = offset + rotation @ shape.offset
            rotation = rotation @ matrix
            shape = shape.source
        if not isinstance(shape, (Cuboid, Cylinder, Tube)):
            raise ValueError(
                "A magnet is a Cuboid, a Cylinder or a Tube, not a "
                f"{type(shape).__name__}"
            )
        if not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-9):
            raise ValueError(
                "The shape of a magnet may be moved and rotated, not scaled or sheared"
            )
        if shape.inverted:
            raise ValueError("The shape of a magnet cannot be inverted")
        if shape.fillet > 0:
            raise ValueError("The shape of a magnet cannot have a fillet")

        # the cylinders the solid is made of, as (sign, radius); none for a cuboid
        self._cylinders: tuple[tuple[int, float], ...] = ()
        if isinstance(shape, Cuboid):
            self._half = 0.5 * _vector(shape.side_lengths, "side_lengths")
            if not np.all(self._half > 0):
                raise ValueError("The sides of a magnet must be positive")
            midpoint = _vector(shape.midpoint, "midpoint")
        else:
            self._half = np.array([0.0, 0.0, shape._half_length])
            midpoint = np.asarray(shape.midpoint)
            rotation_of_axis = _frame_of(np.asarray(shape.axis))
            if isinstance(shape, Tube):
                self._cylinders = ((1, shape.outer_radius), (-1, shape.inner_radius))
            else:
                self._cylinders = ((1, shape.radius),)
        self._centre = rotation @ midpoint + offset
        #: columns: the axes of the magnet in the frame of the points
        self._frame = rotation if not self._cylinders else rotation @ rotation_of_axis
        self._volume = shape.volume()
        radius = max((r for _, r in self._cylinders), default=0.0)
        self._reach = _FAR * float(np.hypot(np.linalg.norm(self._half), radius))
        # the second moments of the solid over its volume, along its own axes
        moments = self._half**2 / 3
        if self._cylinders:
            moments[:2] = sum(r**2 for _, r in self._cylinders) / 4
        moments = self._frame @ np.diag(moments) @ self._frame.T
        #: the traceless tensor of the second term, in units of the cube root of the volume
        self._size = float(np.cbrt(self._volume))
        self._quadrupole = 3 * moments - np.trace(moments) * np.eye(3)
        self._quadrupole /= self._size**2

    def _local(self, points: np.ndarray) -> np.ndarray:
        return self._frame.T @ (points - self._centre[:, None])

    def _evaluate(self, points: np.ndarray, quantity: str) -> np.ndarray:
        """``quantity`` ("field" or "potential") at finite ``(3, n)`` host points."""
        if quantity == "field":
            _magpylib()  # missing: an error at any distance
        relative = points - self._centre[:, None]
        # the largest coordinate first: its square may exceed the range of a float
        largest = np.maximum(np.abs(relative).max(axis=0), np.finfo(float).tiny)
        length = np.linalg.norm(relative / largest, axis=0)
        # the length is 1 to sqrt(3), but 0 in the centre
        far = largest > self._reach / np.maximum(length, 1.0)
        result = np.empty_like(points)
        if np.any(far):
            n = relative[:, far] / largest[far] / length[far]
            # the size over the distance, so that no power of the distance is formed
            ratio = self._size / largest[far] / length[far]
            result[:, far] = getattr(self, f"_far_{quantity}")(n, ratio)
        if not np.all(far):
            result[:, ~far] = getattr(self, f"_near_{quantity}")(points[:, ~far])
        return result

    def _far_field(self, n: np.ndarray, ratio: np.ndarray) -> np.ndarray:
        """B of the dipole and the next term, in the direction ``n``."""
        j, a = self.polarization[:, None], self._quadrupole
        nj, an = np.sum(n * j, axis=0), a @ n
        s = np.sum(n * an, axis=0)
        second = a @ j - 5 * an * nj - 2.5 * j * s - 5 * n * np.sum(j * an, axis=0)
        second += 17.5 * n * s * nj
        return ((3 * n * nj - j) * ratio**3 + second * ratio**5) / (4 * np.pi)

    def _far_potential(self, n: np.ndarray, ratio: np.ndarray) -> np.ndarray:
        """A of the dipole and the next term, in the direction ``n``."""
        an = self._quadrupole @ n
        surface = n * ratio**2 - (an - 2.5 * n * np.sum(n * an, axis=0)) * ratio**4
        j = self.polarization[:, None]
        return self._size * np.cross(j, surface, axis=0) / (4 * np.pi)

    def _near_field(self, points: np.ndarray) -> np.ndarray:
        """B from magpylib."""
        magpylib = _magpylib()
        local = self._local(points)
        polarization = self._frame.T @ self.polarization
        result = np.zeros_like(local)
        if not self._cylinders:
            half = self._half
            edges = np.minimum(_EDGE * half.max(), 0.01 * half)
            moved = _off_surface(np.abs(local), half, edges, (-1, -1, -1))
            local = np.copysign(np.stack(moved), local)
            cuboid = magpylib.magnet.Cuboid(
                dimension=2 * half, polarization=polarization
            )
            result += np.reshape(cuboid.getB(local.T), (-1, 3)).T
        else:
            half = self._half[2]
            rho = np.hypot(local[0], local[1])
            for sign, radius in self._cylinders:
                # just inside the solid: within the outer radius, outside the bore
                moved, height = _off_surface(
                    (rho, np.abs(local[2])),
                    (radius, half),
                    (_EDGE * radius, _EDGE * half),
                    (-sign, -1),
                )
                scale = np.divide(moved, rho, out=np.ones_like(rho), where=rho > 0)
                at = np.stack(
                    [local[0] * scale, local[1] * scale, np.copysign(height, local[2])]
                )
                cylinder = magpylib.magnet.Cylinder(
                    dimension=(2 * radius, 2 * half), polarization=polarization
                )
                result += sign * np.reshape(cylinder.getB(at.T), (-1, 3)).T
        return self._frame @ result

    def _near_potential(self, points: np.ndarray) -> np.ndarray:
        """A from the closed forms."""
        local = self._local(points)
        if not self._cylinders:
            surface = _cuboid_surface_integral(local, self._half)
        else:
            surface = sum(
                sign * _cylinder_surface_integral(local, radius, self._half[2])
                for sign, radius in self._cylinders
            )
        surface = self._frame @ surface
        return np.cross(self.polarization, surface, axisb=0, axisc=0) / (4 * np.pi)

    def magnetic_field(self, points: Array) -> Array:
        """B in tesla at the ``(3, n)`` points, inside the magnet too (B, not mu_0 H).

        On a face it is the value just inside the magnet. On an edge B grows with the logarithm
        of the distance: within 1e-6 of the half size (of a cuboid's longest one) it is taken at
        that distance inside the magnet.

        Parameters
        ----------
        points : array_like, shape (3, n)
            Coordinates in metres.

        Returns
        -------
        array, shape (3, n)
            B in float64 on the active backend; NaN where a coordinate is not finite.
        """
        return Magnets([self]).magnetic_field(points)

    def vector_potential(self, points: Array) -> Array:
        """A in T m at the ``(3, n)`` points, in the Coulomb gauge; finite everywhere.

        Parameters
        ----------
        points : array_like, shape (3, n)
            Coordinates in metres.

        Returns
        -------
        array, shape (3, n)
            A in float64 on the active backend; NaN where a coordinate is not finite.
        """
        return Magnets([self]).vector_potential(points)

    def __repr__(self) -> str:
        return f"Magnet({self.shape!r}, polarization={self.polarization.tolist()})"


class Magnets(Sequence):
    """Several `Magnet` objects, whose fields add up. Without any, the field is zero.

    Example
    -------
    A small planar magnetron: a disc magnet within a ring of the opposite polarity::

        magnets = Magnets(
            [
                Magnet(Cylinder((0, 0, -0.02), (0, 0, -0.01), 0.005), (0, 0, 1.2)),
                Magnet(Tube((0, 0, -0.02), (0, 0, -0.01), 0.02, 0.025), (0, 0, -1.2)),
            ]
        )
        b = magnets.magnetic_field(grid.node_points())
    """

    def __init__(self, magnets: Iterable[Magnet] = ()) -> None:
        self._magnets = tuple(magnets)
        for magnet in self._magnets:
            if not isinstance(magnet, Magnet):
                raise TypeError(f"Expected a Magnet, got {type(magnet).__name__}")

    def _sum(self, points: Array, quantity: str) -> Array:
        host = np.asarray(xp.to_numpy(_component_major(points, 3)), dtype=np.float64)
        finite = np.all(np.isfinite(host), axis=0)
        result = np.full_like(host, np.nan)
        result[:, finite] = 0.0
        if np.any(finite):
            at = host[:, finite]
            for magnet in self._magnets:
                result[:, finite] += magnet._evaluate(at, quantity)
        return xp.asarray(result)

    @sp.profile("simgeometry.magnetic_field", tags=_PROFILE_TAGS)
    def magnetic_field(self, points: Array) -> Array:
        """B in tesla at the ``(3, n)`` points; see `Magnet.magnetic_field`."""
        return self._sum(points, "field")

    @sp.profile("simgeometry.vector_potential", tags=_PROFILE_TAGS)
    def vector_potential(self, points: Array) -> Array:
        """A in T m at the ``(3, n)`` points; see `Magnet.vector_potential`."""
        return self._sum(points, "potential")

    def __getitem__(self, index):
        if isinstance(index, slice):
            return Magnets(self._magnets[index])
        return self._magnets[index]

    def __iter__(self) -> Iterator[Magnet]:
        return iter(self._magnets)

    def __len__(self) -> int:
        return len(self._magnets)

    def __repr__(self) -> str:
        return f"Magnets({list(self._magnets)!r})"
