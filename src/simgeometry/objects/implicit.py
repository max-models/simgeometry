"""Callable geometry adapters: implicit level sets and membership shapes.

`ImplicitShape` wraps a signed level-set callable (negative inside) and has a
level set for crossings, distances and edits; `MembershipShape` wraps a Boolean
membership callable and has none, so crossings fall back to sampling. Both are
1D, 2D or 3D shapes with caller-supplied finite bounds, so they work everywhere
a primitive shape does (`contains`, `level_set`, Boolean parts, collections) and
serve as adapters for analytic geometry defined outside simgeometry.
"""

from __future__ import annotations

from collections.abc import Callable

import cunumpy as xp
import numpy as np

from simgeometry._types import Array, BoundsLike, ConfigValue
from simgeometry.shapes import Shape, _component_major


def _bounds(
    lower_bound: BoundsLike, upper_bound: BoundsLike, ndim: int | None
) -> tuple[int, tuple[float, ...], tuple[float, ...]]:
    """Validate bounds of ``ndim`` (inferred from their lengths if None)."""
    lower = np.asarray(xp.to_numpy(xp.asarray(lower_bound, dtype=float)), dtype=float)
    upper = np.asarray(xp.to_numpy(xp.asarray(upper_bound, dtype=float)), dtype=float)
    if lower.ndim != 1 or upper.ndim != 1:
        raise ValueError("Bounds must be 1-vectors")
    if lower.shape != upper.shape:
        raise ValueError(
            f"Lower and upper bounds must have the same length, got {lower.shape} "
            f"and {upper.shape}"
        )
    if ndim is None:
        ndim = int(lower.shape[0])
    if int(ndim) != ndim or not 1 <= int(ndim) <= 3:
        raise ValueError("ndim must be 1, 2 or 3")
    if lower.shape != (int(ndim),):
        raise ValueError(f"Bounds must have {int(ndim)} entries, got {lower.shape[0]}")
    if not (np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))):
        raise ValueError("Bounds must be finite")
    if np.any(upper < lower):
        raise ValueError("Each upper bound must not be below its lower bound")
    return int(ndim), tuple(float(v) for v in lower), tuple(float(v) for v in upper)


def _points(points: Array, ndim: int) -> Array:
    """Component-major points, shape ``(ndim, n)``."""
    return _component_major(points, ndim)


class ImplicitShape(Shape):
    """A shape from a signed level-set callable, negative inside.

    ``level_set(points)`` takes the component-major points ``(ndim, n)`` and
    returns ``(n,)`` signed values (negative inside, positive outside, zero on
    the boundary, or a level set with that sign). The shape is closed where the
    callable is non-positive. Pass ``exact=True`` when the callable is an exact
    signed distance (``level_set_exact``); otherwise it is a bound. Pass
    ``inverted=True`` to cover everything except the negative region (the base
    class flips the sign of `level_set` and `contains_points`).

    Example
    -------
    A disc of radius 0.4 around (0.5, 0.5) from its implicit function::

        disc = ImplicitShape(
            lambda p: xp.sqrt((p[0] - 0.5) ** 2 + (p[1] - 0.5) ** 2) - 0.4,
            (0.0, 0.0),
            (1.0, 1.0),
            exact=True,
        )
    """

    has_level_set = True
    level_set_exact = False

    def __init__(
        self,
        level_set: Callable[[Array], Array],
        lower_bound: BoundsLike,
        upper_bound: BoundsLike,
        *,
        ndim: int | None = None,
        exact: bool = False,
        bc: ConfigValue = None,
        inverted: bool = False,
    ) -> None:
        """Wrap ``level_set`` in the box ``lower_bound`` .. ``upper_bound``."""
        if not callable(level_set):
            raise TypeError("level_set must be callable")
        dim, lower, upper = _bounds(lower_bound, upper_bound, ndim)
        self._level_set_function = level_set
        self._bc = bc
        self._inverted = bool(inverted)
        self.level_set_exact = bool(exact)
        super().__init__(ndim=dim, lower_bound=lower, upper_bound=upper)

    @property
    def level_set_function(self) -> Callable[[Array], Array]:
        """The wrapped callable (before inversion)."""
        return self._level_set_function

    def _evaluate(self, points: Array) -> Array:
        values = self._level_set_function(points)
        values = xp.asarray(values, dtype=float)
        expected = (points.shape[1],)
        if values.shape != expected:
            raise ValueError(
                f"level_set callback must return {expected} values, got {values.shape}"
            )
        return values

    def _level_set(self, points: Array) -> Array:
        if points.shape[1] == 0:
            return xp.zeros(0, dtype=float)
        return self._evaluate(points)

    def contains_points(self, points: Array) -> Array:
        """Vectorised membership: the level set is non-positive (negated if inverted)."""
        points = _points(points, self.ndim)
        if points.shape[1] == 0:
            return xp.zeros(0, dtype=bool)
        return xp.asarray(self.level_set(points) <= 0.0, dtype=bool)

    def contains(self, coords: Array) -> bool:
        """Whether one coordinate tuple lies inside the shape."""
        point = np.asarray(xp.to_numpy(xp.asarray(coords, dtype=float)), dtype=float)
        if point.shape != (self.ndim,):
            raise ValueError(
                f"Expected {self.ndim} coordinates, got shape {point.shape}"
            )
        values = self.level_set(point[:, None])
        return bool(xp.to_numpy(values)[0] <= 0.0)

    def volume(self) -> float:
        """Not available analytically for a callable level set."""
        raise NotImplementedError("volume() is not available for an ImplicitShape")

    def surface_area(self) -> float:
        """Not available analytically for a callable level set."""
        raise NotImplementedError(
            "surface_area() is not available for an ImplicitShape"
        )


class MembershipShape(Shape):
    """A shape from a Boolean membership callable, without a level set.

    ``contains(points)`` takes the component-major points ``(ndim, n)`` and
    returns ``(n,)`` truth values. Crossings and distances are found by sampling
    membership (as for `FunctionObject2D`/`FunctionObject3D`), so thin features
    can be missed unless the sampling is fine enough.
    """

    has_level_set = False

    def __init__(
        self,
        contains: Callable[[Array], Array],
        lower_bound: BoundsLike,
        upper_bound: BoundsLike,
        *,
        ndim: int | None = None,
        bc: ConfigValue = None,
        inverted: bool = False,
    ) -> None:
        """Wrap ``contains`` in the box ``lower_bound`` .. ``upper_bound``."""
        if not callable(contains):
            raise TypeError("contains must be callable")
        dim, lower, upper = _bounds(lower_bound, upper_bound, ndim)
        self._contains_function = contains
        self._bc = bc
        self._inverted = bool(inverted)
        super().__init__(ndim=dim, lower_bound=lower, upper_bound=upper)

    @property
    def contains_function(self) -> Callable[[Array], Array]:
        """The wrapped callable (before inversion)."""
        return self._contains_function

    def contains_points(self, points: Array) -> Array:
        """Vectorised membership; inverted for an inverted shape."""
        points = _points(points, self.ndim)
        if points.shape[1] == 0:
            return xp.zeros(0, dtype=bool)
        result = xp.asarray(self._contains_function(points), dtype=bool)
        expected = (points.shape[1],)
        if result.shape != expected:
            raise ValueError(
                f"contains callback must return {expected} values, got {result.shape}"
            )
        return ~result if self.inverted else result

    def contains(self, coords: Array) -> bool:
        """Whether one coordinate tuple lies inside the shape."""
        point = np.asarray(xp.to_numpy(xp.asarray(coords, dtype=float)), dtype=float)
        if point.shape != (self.ndim,):
            raise ValueError(
                f"Expected {self.ndim} coordinates, got shape {point.shape}"
            )
        inside = bool(xp.to_numpy(self.contains_points(point[:, None]))[0])
        return inside

    def volume(self) -> float:
        """Not available analytically for a membership shape."""
        raise NotImplementedError("volume() is not available for a MembershipShape")

    def surface_area(self) -> float:
        """Not available analytically for a membership shape."""
        raise NotImplementedError(
            "surface_area() is not available for a MembershipShape"
        )
