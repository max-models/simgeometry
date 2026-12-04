"""Signed-distance formulas of the primitives and root finding on level sets.

The formulas are the standard exact signed distances of boxes, segments, capped
cones and tori (see Inigo Quilez's 2D and 3D distance functions), written for
component-major arrays. They use only ``xp`` operations, so they run on the active
cunumpy backend (NumPy, or CuPy on a GPU).
"""

from __future__ import annotations

from collections.abc import Callable

import cunumpy as xp
import numpy as np

#: Most Illinois (modified regula falsi) steps before a crossing falls back to
#: bisection of the membership test.
SECANT_STEPS = 12
#: Largest number of (point, edge) pairs a polygon distance broadcasts at once.
MAX_PAIRS = 4_000_000


def has_level_set(shape) -> bool:
    """Whether ``shape`` provides `level_set`."""
    return bool(getattr(shape, "has_level_set", False))


def box_distance(q, half):
    """Signed distance of the points ``q`` (``(ndim, n)``) to the centred box ``half``.

    ``half`` holds the half side lengths, one per row of ``q``.
    """
    d = xp.abs(q) - half
    outside = xp.sqrt(xp.sum(xp.maximum(d, 0.0) ** 2, axis=0))
    inside = xp.minimum(xp.max(d, axis=0), 0.0)
    return outside + inside


def rectangle_distance(x, y, half_x, half_y):
    """Signed distance of ``(x, y)`` to the rectangle ``|x| <= half_x, |y| <= half_y``."""
    dx = xp.abs(x) - half_x
    dy = xp.abs(y) - half_y
    outside = xp.sqrt(xp.maximum(dx, 0.0) ** 2 + xp.maximum(dy, 0.0) ** 2)
    return outside + xp.minimum(xp.maximum(dx, dy), 0.0)


def capped_cone_distance(radial, axial, half_length, r_low, r_high):
    """Signed distance of ``(radial, axial)`` to a frustum of revolution.

    The frustum spans ``-half_length <= axial <= half_length`` with radius ``r_low``
    at the low end and ``r_high`` at the high end; ``radial`` is the distance from
    its axis.
    """
    # distance to the nearer cap: the disc of radius r_low or r_high
    cap_radius = xp.where(axial < 0.0, r_low, r_high)
    cap_x = radial - xp.minimum(radial, cap_radius)
    cap_y = xp.abs(axial) - half_length
    # distance to the slanted side, the segment from (r_high, h) to (r_low, -h)
    side_x, side_y = r_low - r_high, -2.0 * half_length
    length2 = side_x * side_x + side_y * side_y
    t = xp.clip(
        ((radial - r_high) * side_x + (axial - half_length) * side_y) / length2,
        0.0,
        1.0,
    )
    slant_x = radial - (r_high + t * side_x)
    slant_y = axial - (half_length + t * side_y)
    inside = (slant_x < 0.0) & (cap_y < 0.0)
    distance = xp.sqrt(
        xp.minimum(cap_x * cap_x + cap_y * cap_y, slant_x * slant_x + slant_y * slant_y)
    )
    return xp.where(inside, -distance, distance)


def segment_distance(points, starts, ends):
    """Unsigned distance of the ``(2, n)`` points to the nearest of the segments.

    ``starts`` and ``ends`` are ``(2, m)``. Points are processed in chunks so that
    at most `MAX_PAIRS` point-segment pairs are held at once.
    """
    n, m = points.shape[1], starts.shape[1]
    edge = ends - starts
    length2 = xp.sum(edge * edge, axis=0)
    safe = xp.where(length2 > 0, length2, 1.0)
    result = xp.empty(n)
    chunk = max(1, MAX_PAIRS // max(1, m))
    for lo in range(0, n, chunk):
        p = points[:, lo : lo + chunk]
        wx = p[0][:, None] - starts[0][None, :]
        wy = p[1][:, None] - starts[1][None, :]
        t = xp.clip((wx * edge[0][None, :] + wy * edge[1][None, :]) / safe, 0.0, 1.0)
        dx = wx - t * edge[0][None, :]
        dy = wy - t * edge[1][None, :]
        result[lo : lo + chunk] = xp.sqrt(xp.min(dx * dx + dy * dy, axis=1))
    return result


def illinois_roots(
    level: Callable,
    start,
    step,
    t_a,
    t_b,
    f_a,
    f_b,
    tolerance: float,
    steps: int = SECANT_STEPS,
    array_xp=np,
):
    """Roots of ``level(start + t * step)`` bracketed by ``t_a`` and ``t_b``.

    ``level`` maps ``(ndim, m)`` points to ``(m,)`` values; ``f_a`` and ``f_b`` are its
    values at ``t_a`` and ``t_b`` and must have opposite signs. Each Illinois step
    replaces the bracket end of the same sign as the new value by the secant root and
    halves the other end's value if it was kept twice in a row, so both ends converge
    (superlinearly for a smooth level set). An entry has converged when the secant
    step or the bracket is shorter than ``tolerance``, or the level set is down to
    the round-off of the coordinates (``eps * |x|``), below which no step can
    improve the root; converged entries leave the working set.

    ``array_xp`` is the array module of the arguments: NumPy for host arrays, ``xp``
    for arrays on the active cunumpy backend.

    Returns ``(t, t_a, t_b, converged)``: the root estimates and the final brackets,
    with ``t_a`` still on the side of the first ``f_a``.
    """
    ta, tb = array_xp.array(t_a, dtype=float), array_xp.array(t_b, dtype=float)
    fa, fb = array_xp.array(f_a, dtype=float), array_xp.array(f_b, dtype=float)
    out_t, out_a, out_b = ta.copy(), ta.copy(), tb.copy()
    done = array_xp.zeros(fa.shape, dtype=bool)
    active = array_xp.arange(fa.shape[0])
    t = (ta * fb - tb * fa) / (fb - fa)
    # the absolute round-off of level-set values near these points
    noise = np.finfo(float).eps * (
        array_xp.max(array_xp.abs(start), axis=0)
        + array_xp.max(array_xp.abs(step), axis=0)
    )
    replaced_a = None  # which end the previous step replaced
    for _ in range(steps):
        if active.shape[0] == 0:
            break
        f = level(start + t[None, :] * step)
        replace_a = (f > 0) == (fa > 0)
        if replaced_a is not None:
            # Illinois: halve the value of an end kept for the second time in a row
            fb = array_xp.where(replace_a & replaced_a, 0.5 * fb, fb)
            fa = array_xp.where(~(replace_a | replaced_a), 0.5 * fa, fa)
        ta = array_xp.where(replace_a, t, ta)
        fa = array_xp.where(replace_a, f, fa)
        tb = array_xp.where(replace_a, tb, t)
        fb = array_xp.where(replace_a, fb, f)
        replaced_a = replace_a
        root = array_xp.abs(f) <= noise
        t_next = array_xp.where(root, t, (ta * fb - tb * fa) / (fb - fa))
        converged = (
            root
            | (array_xp.abs(t_next - t) <= tolerance)
            | (array_xp.abs(tb - ta) <= tolerance)
        )
        t = t_next
        if bool(array_xp.any(converged)):
            index = active[converged]
            out_t[index], out_a[index], out_b[index] = (
                t[converged],
                ta[converged],
                tb[converged],
            )
            done[index] = True
            keep = ~converged
            active, t, ta, tb, fa, fb, replaced_a, noise = (
                v[keep] for v in (active, t, ta, tb, fa, fb, replaced_a, noise)
            )
            start, step = start[:, keep], step[:, keep]
    out_t[active], out_a[active], out_b[active] = t, ta, tb
    return out_t, out_a, out_b, done


def level_set_gradient(shape, points, spacing: float, array_xp=np):
    """Central-difference gradient ``(ndim, n)`` of ``shape.level_set`` at the points.

    ``array_xp`` is the array module of ``points``, as in `illinois_roots`.
    """

    def level(p):
        values = shape.level_set(p)
        return (
            np.asarray(xp.to_numpy(values), dtype=float) if array_xp is np else values
        )

    ndim = points.shape[0]
    gradient = array_xp.empty(points.shape)
    for axis in range(ndim):
        offset = array_xp.zeros((ndim, 1))
        offset[axis] = spacing
        gradient[axis] = (level(points + offset) - level(points - offset)) / (
            2.0 * spacing
        )
    return gradient


#: Most safeguarded Newton steps of `hyperboloid_tip_distance`; it stops earlier
#: once every root is converged to round-off.
HYPERBOLA_STEPS = 100


def _hyperbola_multiplier(x0, y0, a, b):
    """The Lagrange multiplier of the nearest point on ``x^2/a^2 - y^2/b^2 = 1``, ``x > 0``.

    ``(x0, y0)`` with ``y0 > 0``. The nearest point ``(x, y)`` has
    ``x = a^2 x0 / (a^2 + l)`` and ``y = b^2 y0 / (b^2 - l)``, where ``l`` is the root of
    ``F(l) = a^2 x0^2 / (a^2 + l)^2 - b^2 y0^2 / (b^2 - l)^2 - 1``: on
    ``(-a^2, b^2)`` for ``x0 > 0``, where ``F`` falls from ``+inf`` to ``-inf``, and on
    ``(-inf, -a^2)`` for ``x0 < 0``, where the root is unique because the region inside
    the branch is convex (Eberly, "Distance from a point to a hyperbola"). Newton steps
    on ``F``, kept inside the bracket by bisection.
    """
    a2, b2 = a * a, b * b
    tiny = 4.0 * np.finfo(float).eps
    right = x0 > 0.0
    # F(lo) < 0 on the left bracket: a^2 x0^2 / w^2 < 1 for w = 2 a |x0| + a^2
    lo = xp.where(right, -a2, -a2 - (2.0 * a * xp.abs(x0) + a2))
    hi = xp.where(right, b2, -a2)
    result = 0.5 * (lo + hi)
    # the entries still iterating, and their state
    active = xp.arange(result.shape[0])
    lam, x0, y0 = result, x0, y0
    for _ in range(HYPERBOLA_STEPS):
        p, q = a2 + lam, b2 - lam
        u, v = a * x0 / p, b * y0 / q
        f = u * u - v * v - 1.0
        df = -2.0 * (u * u / p + v * v / q)
        # F decreases on the right bracket and has F(lo) < 0 < F(hi) on the left one
        above = (f > 0.0) == right
        lo = xp.where(above, lam, lo)
        hi = xp.where(above, hi, lam)
        newton = lam - f / xp.where(df != 0.0, df, -1.0)
        step = xp.where((newton > lo) & (newton < hi), newton, 0.5 * (lo + hi))
        width = tiny * (a2 + b2 + xp.abs(step))
        converged = (xp.abs(step - lam) <= width) | (hi - lo <= width)
        lam = step
        if bool(xp.any(converged)):
            result[active[converged]] = lam[converged]
            keep = ~converged
            active, lam, lo, hi, x0, y0, right = (
                v[keep] for v in (active, lam, lo, hi, x0, y0, right)
            )
            if active.shape[0] == 0:
                break
    result[active] = lam
    return result


def hyperboloid_tip_distance(radial, depth, a, b, height):
    """Signed distance of ``(radial, depth)`` to the tip of a hyperboloid of revolution.

    The tip is the region inside one sheet of ``x^2/a^2 - rho^2/b^2 = 1`` (``x``
    along the axis from the centre of the hyperboloid), from its apex at ``x = a``
    to the base plane ``height`` behind it; ``depth = x - a`` is the distance behind
    the apex and ``radial`` the distance from the axis. The boundary is the arc of the
    hyperbola up to the base and the base disc of radius
    ``(b / a) sqrt(height^2 + 2 a height)``. The nearest point on the whole sheet is
    unique on the side of the point (`_hyperbola_multiplier`) and the squared distance
    along the arc has no other critical point there, so clamping it to the base rim
    gives the nearest point on the arc.
    """
    a2, b2 = a * a, b * b
    x0 = a + depth
    y0 = radial
    rim = (b / a) * float(np.sqrt(height * height + 2.0 * a * height))
    base = a + height
    off_axis = y0 > 0.0
    lam = _hyperbola_multiplier(x0, xp.where(off_axis, y0, 1.0), a, b)
    # the nearest point from the multiplier: y from it and x from the hyperbola, which
    # is well conditioned also at the apex; deep inside, where y / l is singular at
    # l = b^2, x from it and y from the hyperbola (the point is far from the curve)
    y_near = b2 * y0 / (b2 - lam)
    x_near = a * xp.sqrt(1.0 + (y_near / b) ** 2)
    x_deep = a2 * x0 / (a2 + lam)
    y_deep = b * xp.sqrt(xp.maximum((x_deep / a) ** 2 - 1.0, 0.0))
    near = lam < 0.5 * b2
    x = xp.where(near, x_near, x_deep)
    y = xp.where(near, y_near, y_deep)
    # on the axis: the apex, or beyond its centre of curvature the ring of nearest points
    beyond = x0 > a + b2 / a
    x_axis = xp.where(beyond, a2 * x0 / (a2 + b2), a)
    y_axis = b * xp.sqrt(xp.maximum((x_axis / a) ** 2 - 1.0, 0.0))
    x = xp.where(off_axis, x, x_axis)
    y = xp.where(off_axis, y, y_axis)
    past = x > base
    x = xp.where(past, base, x)
    y = xp.where(past, rim, y)
    arc2 = (x0 - x) ** 2 + (y0 - y) ** 2
    cap_y = y0 - xp.minimum(y0, rim)
    cap2 = (x0 - base) ** 2 + cap_y * cap_y
    distance = xp.sqrt(xp.minimum(arc2, cap2))
    inside = (x0 > 0.0) & (x0 <= base) & ((x0 / a) ** 2 - (y0 / b) ** 2 >= 1.0)
    return xp.where(inside, -distance, distance)
