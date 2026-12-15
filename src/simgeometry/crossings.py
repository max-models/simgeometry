"""First boundary crossings of many segments at once, for particle pushers.

`crossings` takes the start and end of every particle's step as component-major
``(ndim, N)`` arrays and finds, for each step, the first point where it crosses the
shape's boundary, entering or leaving. Because the whole step is tested, not only its
end point, a fast particle cannot pass through a thin plate unnoticed.

Polygonal 2D shapes (exact outlines), circles, spheres, slanted tubes and axis-aligned
boxes, also with rounded edges (``fillet``), are analytic; affine transforms of them stay analytic.
Triangle meshes (`TriangleMesh`) are exact for their triangles, walked cell by cell
through a grid by a compiled kernel; Fourier surfaces (`FourierSurface`, a stellarator
wall) search their triangulation and refine the hit onto the exact surface by Newton
steps. Every other shape (Boolean
combinations, collections, function objects, ...) is sampled: membership is tested at
``samples`` points along each step and the first change is bisected, so features
thinner than ``1 / samples`` of a step can be missed, and the normals are estimated.
For a shape with a level set (cylinders, tori, Booleans of primitives, ...) the first
change is refined by Illinois steps on the level set instead, and the normal is its
gradient.

Conventions: fractions lie in ``(0, 1]``. A crossing at the very start of a step
(fraction below `START_TOLERANCE`) is not reported, so a particle that stops
exactly on a boundary is not counted again on its next step; a crossing exactly at
the end is. Grazing contacts (a step that touches a circle, or slides along an edge)
are not crossings. Normals have unit length and point out of the region where
``contains`` is true, so they flip for inverted shapes. An open curve (a shape with
``closed = False``) has no inside: its normal faces the incoming step.

A `GeometryCollection` is a set of absorbing surfaces
(dump plates, calorimeter panels, a duct): each object is tested on its own path
(analytic where it is), the earliest crossing wins and ``surface`` tells which object
was hit, so `Crossings.per_surface` sums the power each surface receives.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cunumpy as xp
import numpy as np
import scope_profiler as sp
from methodcard import ConvergenceProblem, Rule, method

from simgeometry._level_set import has_level_set, illinois_roots, level_set_gradient
from simgeometry._profiling import _PROFILE_TAGS
from simgeometry._rounded_box import rounded_box_interval, rounded_box_normal
from simgeometry.shapes import _component_major

#: Crossings closer than this fraction to the start of a step are ignored.
START_TOLERANCE = 1e-12
#: Largest number of (segment, edge) pairs a polygon test broadcasts at once.
MAX_PAIRS = 4_000_000


@dataclass(frozen=True)
class Crossings:
    """First boundary crossing of each segment.

    ``hit`` is ``(N,)``; ``fraction`` is ``(N,)`` in ``(0, 1]``; ``point`` and
    ``normal`` are ``(ndim, N)``. Where ``hit`` is false they are NaN. ``exact`` is
    true for analytic results and false for sampled ones.

    For a collection, ``surface`` ``(N,)`` is the index into ``names`` of the object
    hit first (-1 for none); for a single shape it is 0 where ``hit`` and ``names`` is
    empty.
    """

    hit: Any
    fraction: Any
    point: Any
    normal: Any
    exact: bool
    surface: Any = None
    names: tuple[str, ...] = ()

    def per_surface(self, weights=None) -> dict[str, float]:
        """Sum ``weights`` ``(N,)`` (default 1, a count) of the steps hitting each surface.

        Returns ``{name: total}`` for every object of the collection, in its order.
        """
        if not self.names:
            raise ValueError("per_surface needs the crossings of a GeometryCollection")
        surface = np.asarray(xp.to_numpy(self.surface))
        w = np.ones(surface.shape) if weights is None else weights
        w = np.broadcast_to(np.asarray(xp.to_numpy(w), float), surface.shape)
        totals = np.bincount(surface[surface >= 0], w[surface >= 0], len(self.names))
        return dict(zip(self.names, totals.tolist(), strict=True))

    def __len__(self) -> int:
        return int(self.hit.shape[0])


def _flip(shape, normal):
    return -normal if shape.inverted else normal


def _first_of_interval(t0, t1):
    """First crossing of a convex shape whose line occupies ``(t0, t1)``, or inf."""
    inf = xp.full(t0.shape, xp.inf)
    entering = (t0 > START_TOLERANCE) & (t0 <= 1.0)
    leaving = ~entering & (t1 > START_TOLERANCE) & (t1 <= 1.0)
    proper = t0 < t1  # touching (t0 == t1) is not a crossing
    t = xp.where(entering, t0, xp.where(leaving, t1, inf))
    return xp.where(proper, t, inf), entering


def _ball(shape, a, d):
    centre = xp.asarray(np.asarray(xp.to_numpy(shape.midpoint), float))[:, None]
    radius = float(shape.radius)
    rel = a - centre
    aa = xp.sum(d * d, axis=0)
    bb = xp.sum(rel * d, axis=0)
    cc = xp.sum(rel * rel, axis=0) - radius**2
    safe = xp.where(aa > 0, aa, 1.0)
    disc = bb * bb - aa * cc
    root = xp.sqrt(xp.where(disc > 0, disc, 0.0))
    valid = (aa > 0) & (disc > 0)
    t0 = xp.where(valid, (-bb - root) / safe, xp.inf)
    t1 = xp.where(valid, (-bb + root) / safe, xp.inf)
    t, _ = _first_of_interval(t0, t1)
    finite = xp.isfinite(t)
    point = a + xp.where(finite, t, 0.0)[None, :] * d
    normal = (point - centre) / radius
    return t, _flip(shape, normal)


def _box(shape, a, d):
    lower = np.asarray(xp.to_numpy(shape.lower_bound), float).reshape(-1)
    upper = np.asarray(xp.to_numpy(shape.upper_bound), float).reshape(-1)
    n = a.shape[1]
    t0 = xp.full(n, -xp.inf)
    t1 = xp.full(n, xp.inf)
    enter_axis = xp.zeros(n, dtype=int)
    exit_axis = xp.zeros(n, dtype=int)
    for k in range(shape.ndim):
        moving = d[k] != 0
        safe = xp.where(moving, d[k], 1.0)
        lo = (lower[k] - a[k]) / safe
        hi = (upper[k] - a[k]) / safe
        near = xp.where(moving, xp.minimum(lo, hi), -xp.inf)
        far = xp.where(moving, xp.maximum(lo, hi), xp.inf)
        # a step parallel to this axis's faces never crosses them; outside the slab
        # it misses the box entirely
        outside = ~moving & ((a[k] < lower[k]) | (a[k] > upper[k]))
        near = xp.where(outside, xp.inf, near)
        far = xp.where(outside, -xp.inf, far)
        enter_axis = xp.where(near > t0, k, enter_axis)
        exit_axis = xp.where(far < t1, k, exit_axis)
        t0 = xp.maximum(t0, near)
        t1 = xp.minimum(t1, far)
    t, entering = _first_of_interval(t0, t1)
    axis = xp.where(entering, enter_axis, exit_axis)
    # leaving through a face moves along +d; entering moves against the face normal
    sign = xp.where(entering, -1.0, 1.0)
    normal = xp.zeros(a.shape)
    for k in range(shape.ndim):
        normal[k] = xp.where(axis == k, sign * xp.sign(d[k]), 0.0)
    return t, _flip(shape, normal)


def _rounded_box(shape, a, d):
    lower = np.asarray(xp.to_numpy(shape.lower_bound), float).reshape(-1)
    upper = np.asarray(xp.to_numpy(shape.upper_bound), float).reshape(-1)
    centre, half = 0.5 * (lower + upper), 0.5 * (upper - lower)
    t0, t1 = rounded_box_interval(a, d, centre, half, shape.fillet, array_xp=xp)
    t, _ = _first_of_interval(t0, t1)
    point = a + xp.where(xp.isfinite(t), t, 0.0)[None, :] * d
    normal = rounded_box_normal(point, centre, half, shape.fillet, array_xp=xp)
    return t, _flip(shape, normal)


def _polygon_chunk(a, d, p, e, edge_length):
    d0, d1 = d[0][:, None], d[1][:, None]
    w0 = p[0][None, :] - a[0][:, None]
    w1 = p[1][None, :] - a[1][:, None]
    den = d0 * e[1][None, :] - d1 * e[0][None, :]
    step = xp.sqrt(d0 * d0 + d1 * d1)
    proper = xp.abs(den) > 1e-14 * step * edge_length[None, :]
    safe = xp.where(proper, den, 1.0)
    t = (w0 * e[1][None, :] - w1 * e[0][None, :]) / safe
    u = (w0 * d1 - w1 * d0) / safe
    tol = 1e-12
    valid = (
        proper & (u >= -tol) & (u <= 1 + tol) & (t > START_TOLERANCE) & (t <= 1 + tol)
    )
    t = xp.where(valid, xp.minimum(t, 1.0), xp.inf)
    edge = xp.argmin(t, axis=1) if t.shape[1] else xp.zeros(t.shape[0], dtype=int)
    first = (
        xp.take_along_axis(t, edge[:, None], axis=1)[:, 0]
        if t.shape[1]
        else xp.full(t.shape[0], xp.inf)
    )
    return first, edge


def _polygon(shape, a, d):
    closed = getattr(shape, "closed", True)
    starts, ends = [], []
    for loop in shape.outlines():
        loop = np.asarray(loop, float)
        if closed:
            starts.append(loop)
            ends.append(np.roll(loop, -1, axis=1))
        else:
            starts.append(loop[:, :-1])
            ends.append(loop[:, 1:])
    p = xp.asarray(np.concatenate(starts, axis=1))
    e = xp.asarray(np.concatenate(ends, axis=1)) - p
    edge_length = xp.sqrt(xp.sum(e * e, axis=0))
    n = a.shape[1]
    chunk = max(1, MAX_PAIRS // max(1, p.shape[1]))
    t = xp.full(n, xp.inf)
    edge = xp.zeros(n, dtype=int)
    for lo in range(0, n, chunk):
        sl = slice(lo, min(n, lo + chunk))
        t_part, edge_part = _polygon_chunk(a[:, sl], d[:, sl], p, e, edge_length)
        t[sl] = t_part
        edge[sl] = edge_part
    # right-hand normal of the edge: out of a counter-clockwise loop's inside
    ex, ey = e[0][edge], e[1][edge]
    length = edge_length[edge]
    normal = xp.stack((ey / length, -ex / length))
    if closed:
        return t, _flip(shape, normal)
    facing = xp.sum(normal * d, axis=0)
    return t, xp.where(facing > 0, -normal, normal)


def _level_set_refined(shape, a, d, has, lo, hi, iterations):
    """Crossings ``(n,)`` in the sampled brackets where the level set changes sign.

    Returns the fractions (NaN where not refined) and the indices of the segments
    left for bisection: those whose level set does not change sign over the bracket
    and those the Illinois steps did not settle.
    """
    n = a.shape[1]
    t = xp.full(n, xp.nan)
    f_lo = xp.asarray(shape.level_set(a + lo[None, :] * d), dtype=float)
    f_hi = xp.asarray(shape.level_set(a + hi[None, :] * d), dtype=float)
    secant = has & (f_lo * f_hi < 0)
    chosen = xp.flatnonzero(secant)
    if chosen.shape[0]:
        roots, _, _, done = illinois_roots(
            lambda p: xp.asarray(shape.level_set(p), dtype=float),
            a[:, chosen],
            d[:, chosen],
            lo[chosen],
            hi[chosen],
            f_lo[chosen],
            f_hi[chosen],
            2.0**-iterations,
            array_xp=xp,
        )
        t[chosen[done]] = roots[done]
        secant[chosen[~done]] = False
    return t, xp.flatnonzero(has & ~secant)


def _level_set_normal(shape, points):
    """Unit gradient of the level set at the points: out of the contains-region."""
    extent = np.asarray(xp.to_numpy(shape.upper_bound), float) - np.asarray(
        xp.to_numpy(shape.lower_bound), float
    )
    scale = float(np.max(extent)) if np.all(np.isfinite(extent)) else 1.0
    gradient = level_set_gradient(shape, points, 1e-7 * scale, array_xp=xp)
    length = xp.sqrt(xp.sum(gradient * gradient, axis=0))
    return gradient / xp.where(length > 0, length, xp.nan)[None, :]


def _contains(shape, points):
    return xp.asarray(shape.contains_points(points), dtype=bool)


def _inside(shape, a, d, ts):
    """Membership ``(n, len(ts))`` at ``a + ts * d``, in chunks of at most MAX_PAIRS."""
    n, m = a.shape[1], ts.shape[0]
    rows = []
    chunk = max(1, MAX_PAIRS // m)
    for lo in range(0, n, chunk):
        sl = slice(lo, min(n, lo + chunk))
        points = a[:, sl, None] + d[:, sl, None] * ts[None, None, :]
        k = points.shape[1]
        rows.append(_contains(shape, points.reshape(a.shape[0], k * m)).reshape(k, m))
    return xp.concatenate(rows, axis=0)


def _estimated_normal(shape, points):
    """Unit normal out of the contains-region from membership in many directions.

    The vectorised form of `simgeometry.queries.estimate_surface_normal`: each
    point is probed a small distance away in a fan (2D) or sphere (3D) of directions.
    """
    ndim, n = points.shape
    if ndim == 1:
        directions = np.array([[-1.0, 1.0]])
    elif ndim == 2:
        theta = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        directions = np.stack((np.cos(theta), np.sin(theta)))
    else:
        indices = np.arange(128, dtype=float) + 0.5
        z = 1 - 2 * indices / 128
        theta = np.pi * (1 + np.sqrt(5)) * indices
        radial = np.sqrt(1 - z * z)
        directions = np.stack((radial * np.cos(theta), radial * np.sin(theta), z))
    extent = np.asarray(xp.to_numpy(shape.upper_bound), float) - np.asarray(
        xp.to_numpy(shape.lower_bound), float
    )
    scale = float(np.max(extent)) if np.all(np.isfinite(extent)) else 1.0
    epsilon = max(scale * 1e-5, np.finfo(float).eps * 128)
    directions = xp.asarray(directions)
    m = directions.shape[1]
    if n == 0:
        return xp.zeros((ndim, 0))
    probes = points[:, :, None] + epsilon * directions[:, None, :]
    inside = _contains(shape, probes.reshape(ndim, n * m)).reshape(n, m)
    weights = xp.where(inside, -1.0, 1.0)  # (n, m)
    normal = weights @ directions.T  # (n, ndim)
    length = xp.sqrt(xp.sum(normal * normal, axis=1))
    on_boundary = xp.any(inside, axis=1) & ~xp.all(inside, axis=1) & (length > 0)
    normal = normal / xp.where(length > 0, length, 1.0)[:, None]
    return xp.where(on_boundary[None, :], normal.T, xp.nan)


def _sampled(shape, a, d, samples, iterations):
    """First membership change along each segment, sampled then bisected."""
    n = a.shape[1]
    ndim = a.shape[0]
    if n == 0:
        return xp.full(0, xp.inf), xp.zeros((ndim, 0))
    ts = xp.linspace(0.0, 1.0, samples + 1)
    state = _inside(shape, a, d, ts)  # (n, samples + 1)
    change = state[:, :-1] != state[:, 1:]
    has = xp.any(change, axis=1)
    index = xp.argmax(change, axis=1)
    lo = ts[index]
    hi = ts[index + 1]
    start_state = xp.take_along_axis(state, index[:, None], axis=1)[:, 0]
    t = xp.full(n, xp.nan)
    rest = xp.flatnonzero(has)  # segments without a membership change need no search
    level = has_level_set(shape)
    if level:
        t, rest = _level_set_refined(shape, a, d, has, lo, hi, iterations)
    if rest.shape[0]:
        lo, hi, start_state = lo[rest], hi[rest], start_state[rest]
        a_rest, d_rest = a[:, rest], d[:, rest]
        for _ in range(iterations):
            mid = 0.5 * (lo + hi)
            same = _contains(shape, a_rest + mid[None, :] * d_rest) == start_state
            lo = xp.where(same, mid, lo)
            hi = xp.where(same, hi, mid)
        t[rest] = 0.5 * (lo + hi)
    t = xp.where(has & (t > START_TOLERANCE), t, xp.inf)
    point = a + xp.where(has, t, 0.0)[None, :] * d
    if level:
        return t, _level_set_normal(shape, point)
    return t, _estimated_normal(shape, point)


def _first(shape, a, d, samples, iterations):
    """Fraction ``(N,)`` (inf without a hit) and normal ``(ndim, N)`` of the first crossing."""
    from simgeometry.objects import (
        Aperture2D,
        Circle,
        Cuboid,
        FourierSurface,
        Line,
        Polygon,
        Rectangle,
        RevolvedPolygon,
        SlantedTube,
        Sphere,
        Triangle,
        TriangleMesh,
    )
    from simgeometry.operations import TransformedShape

    if isinstance(shape, TransformedShape):
        return _transformed(shape, a, d, samples, iterations)
    if isinstance(shape, (Circle, Sphere)):
        return (*_ball(shape, a, d), True)
    if isinstance(shape, (SlantedTube, RevolvedPolygon)):
        t, normal = shape._first_crossing(a, d, START_TOLERANCE)
        return t, _flip(shape, normal), True
    if isinstance(shape, (TriangleMesh, FourierSurface)):
        t, normal, exact = shape._first_crossing(a, d, START_TOLERANCE)
        return t, _flip(shape, normal), exact
    if isinstance(shape, (Rectangle, Cuboid)) and shape.fillet > 0:
        return (*_rounded_box(shape, a, d), True)
    if isinstance(shape, (Rectangle, Cuboid, Line)):
        return (*_box(shape, a, d), True)
    polygonal = (Polygon, Triangle, Aperture2D)
    if shape.ndim == 2 and (
        getattr(shape, "exact_outline", False) or isinstance(shape, polygonal)
    ):
        return (*_polygon(shape, a, d), True)
    return (*_sampled(shape, a, d, samples, iterations), False)


def _collection(shape, a, d, samples, iterations):
    """First crossing over the objects of a collection, with the index of the object."""
    t = xp.full(a.shape[1], xp.inf)
    normal = xp.full(a.shape, xp.nan)
    surface = xp.full(a.shape[1], -1, dtype=xp.int64)
    exact = True
    for index, obj in enumerate(shape.objects):
        t_obj, n_obj, e_obj = _first(obj, a, d, samples, iterations)
        exact = exact and e_obj
        closer = t_obj < t
        t = xp.where(closer, t_obj, t)
        normal = xp.where(closer[None, :], n_obj, normal)
        surface = xp.where(closer, index, surface)
    return t, normal, exact, surface


def _fraction(shape, start, end) -> float:
    """The fraction of the first crossing of one step (for the rules of the tests)."""
    result = crossings(shape, np.reshape(start, (-1, 1)), np.reshape(end, (-1, 1)))
    return float(np.asarray(xp.to_numpy(result.fraction))[0])


def _crossing_rules() -> dict:
    """The SymPy rules of the analytic crossings: a circle and a box (for the tests)."""
    import sympy

    from simgeometry.objects import Circle, Rectangle

    x0, y0, x1, y1, r = sympy.symbols("x0 y0 x1 y1 r", real=True)
    dx, dy = x1 - x0, y1 - y0
    alpha, beta = dx**2 + dy**2, x0 * dx + y0 * dy
    gamma = x0**2 + y0**2 - r**2
    ball = (-beta - sympy.sqrt(beta**2 - alpha * gamma)) / alpha
    slab = sympy.Max(
        sympy.Min((-1 - x0) / dx, (1 - x0) / dx),
        sympy.Min((-0.8 - y0) / dy, (0.8 - y0) / dy),
    )
    ranges = {"x0": (-3.0, -2.0), "y0": (-2.0, 2.0), "x1": (-0.5, 0.5)}
    ranges |= {"y1": (-0.5, 0.5), "r": (0.6, 1.0)}

    def circle(x0, y0, x1, y1, r):
        return _fraction(Circle((0.0, 0.0), r), (x0, y0), (x1, y1))

    def box(x0, y0, x1, y1):
        return _fraction(Rectangle((0.0, 0.0), (2.0, 1.6)), (x0, y0), (x1, y1))

    return {
        "ball": Rule(ball, implementation=circle, ranges=ranges),
        "slab": Rule(slab, implementation=box, ranges=ranges),
    }


def _sampled_problem() -> ConvergenceProblem:
    """Bisected crossings of the bore of an `Aperture3D` (no level set), against the exact ones."""
    from simgeometry.objects import Aperture3D

    radius = 0.5
    bore = Aperture3D("z", (0.0, 0.0), ((0.0, radius),), (-1, -1, -1), (1, 1, 1))
    rng = np.random.default_rng(1)
    y = rng.uniform(-0.4, 0.4, 2000)
    z = rng.uniform(-0.5, 0.5, 2000)
    x0 = rng.uniform(-0.3, 0.0, 2000)
    start = np.stack((x0, y, z))
    end = np.stack((np.full(2000, 0.9), y, z))
    exact = (np.sqrt(radius**2 - y**2) - x0) / (0.9 - x0)

    def error(width: float) -> float:
        iterations = round(-np.log2(width))
        found = crossings(bore, start, end, samples=16, iterations=iterations)
        return float(np.mean(np.abs(np.asarray(xp.to_numpy(found.fraction)) - exact)))

    return ConvergenceProblem(error, steps=[2.0**-6, 2.0**-8, 2.0**-10, 2.0**-12])


@method(
    equations={
        "ball": r"t = \frac{-\beta \mp \sqrt{\beta^2 - \alpha\gamma}}{\alpha}, \qquad \alpha = d\cdot d, \quad \beta = (a - c)\cdot d, \quad \gamma = |a - c|^2 - r^2",
        "slab": r"t_k^\pm = \frac{l_k - a_k}{d_k}, \frac{u_k - a_k}{d_k}, \qquad t_0 = \max_k \min(t_k^-, t_k^+), \quad t_1 = \min_k \max(t_k^-, t_k^+)",
        "first": r"t = \begin{cases} t_0 & t_0 \in (10^{-12}, 1] \text{ (entering)} \\ t_1 & t_1 \in (10^{-12}, 1] \text{ (leaving)} \end{cases}, \qquad \text{none if } t_0 \ge t_1",
        "polygon": r"t = \frac{w \times e}{d \times e}, \quad u = \frac{w \times d}{d \times e}, \qquad w = v_j - a, \quad e = v_i - v_j, \quad a \times b = a_x b_y - a_y b_x",
        "transformed": r"a' = M^{-1}(a - o), \quad d' = M^{-1} d, \qquad n = \frac{M^{-T} n'}{|M^{-T} n'|}",
        "bisection": r"[t_\mathrm{lo}, t_\mathrm{hi}] \ni \tfrac{k}{s} \text{ first membership change}, \quad \text{halved } m \text{ times}, \quad t = \tfrac12 (t_\mathrm{lo} + t_\mathrm{hi})",
        "illinois": r"t = \frac{t_a f_b - t_b f_a}{f_b - f_a}, \qquad f = \phi(a + t d), \quad f_a \leftarrow f_a / 2 \text{ if } a \text{ is kept twice in a row}",
        "normal": r"n = \frac{\nabla\phi}{|\nabla\phi|}, \qquad \partial_k \phi \approx \frac{\phi(p + \delta e_k) - \phi(p - \delta e_k)}{2\delta}",
    },
    order=1,
    assumptions=(
        r"each step $a \to b$, $d = b - a$; the first crossing $t \in (0, 1]$, entering or leaving; crossings at $t \le 10^{-12}$ are ignored, at $t = 1$ counted; grazing contacts and zero steps are not crossings",
        r"analytic (`exact`): balls, boxes and rounded boxes (the hull of the intervals of the inner box widened along one axis and the discs, edge cylinders and corner balls of radius $f$), polygonal 2D shapes ($|d \times e| > 10^{-14}|d||e|$, $u \in [-10^{-12}, 1 + 10^{-12}]$), slanted tubes and affine images of them, triangle meshes (Möller–Trumbore in the cells of a grid) and Fourier surfaces whose hits were refined onto the surface",
        r"sampled otherwise: membership at $s + 1$ points $t = k/s$ (`samples` $s = 64$), then Illinois steps on the level set to $2^{-m}$ if it changes sign, else $m$ bisections on membership (`iterations` $m = 40$)",
        r"normals point out of the region where `contains` is true: radial for balls, $\mp\operatorname{sign}(d_k)\,e_k$ for boxes, $(e_y, -e_x)/|e|$ for counter-clockwise edges; the level-set gradient ($\delta = 10^{-7}$ times the extent) or 64 (2D) or 128 (3D) membership probes for sampled shapes; flipped for inverted shapes",
        "a `GeometryCollection`: each object on its own path, the earliest crossing wins, the first listed on a tie",
        r"the order is that of the bisection on membership in the final bracket width $2^{-m}$; the analytic paths are exact and Illinois converges superlinearly (about 1.44)",
    ),
    references=(
        "[Dowell and Jarratt, BIT 11, 168 (1971)](https://doi.org/10.1007/BF01934364)",
    ),
    symbolic=_crossing_rules,
    problem=_sampled_problem,
)
@sp.profile("simgeometry.crossings", tags=_PROFILE_TAGS)
def crossings(shape, start, end, *, samples: int = 64, iterations: int = 40):
    """Return the first boundary crossing of each segment ``start[:, i] -> end[:, i]``.

    See the module docstring for the conventions and which shapes are analytic.
    """
    a = _component_major(start, shape.ndim)
    b = _component_major(end, shape.ndim)
    if a.shape != b.shape:
        raise ValueError(f"start {a.shape} and end {b.shape} must have the same shape")
    if int(samples) != samples or samples < 2:
        raise ValueError("samples must be an integer >= 2")
    if int(iterations) != iterations or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    from simgeometry.collection import GeometryCollection

    names = ()
    if isinstance(shape, GeometryCollection):
        names = shape.names
        t, normal, exact, surface = _collection(
            shape, a, b - a, int(samples), int(iterations)
        )
    else:
        t, normal, exact = _first(shape, a, b - a, int(samples), int(iterations))
        surface = None
    hit = xp.isfinite(t)
    surface = xp.where(hit, 0 if surface is None else surface, -1)
    fraction = xp.where(hit, t, xp.nan)
    point = xp.where(hit[None, :], a + xp.where(hit, t, 0.0)[None, :] * (b - a), xp.nan)
    normal = xp.where(hit[None, :], normal, xp.nan)
    return Crossings(hit, fraction, point, normal, exact, surface, names)


def _transformed(shape, a, d, samples, iterations):
    inverse = xp.asarray(shape.inverse)
    offset = xp.asarray(shape.offset)[:, None]
    local_a = inverse @ (a - offset)
    local_d = inverse @ d
    t, normal, exact = _first(shape.source, local_a, local_d, samples, iterations)
    normal = inverse.T @ xp.where(xp.isfinite(normal), normal, 0.0)
    length = xp.sqrt(xp.sum(normal * normal, axis=0))
    normal = normal / xp.where(length > 0, length, xp.nan)
    return t, normal, exact
