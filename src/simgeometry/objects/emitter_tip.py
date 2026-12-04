"""Emitter tips: cones with a hyperboloidal apex, in 3D and as a planar slice."""

from __future__ import annotations

import cunumpy as xp
import numpy as np
from methodcard import method

from simgeometry._level_set import hyperboloid_tip_distance
from simgeometry._types import Array, BoundsLike, ConfigValue
from simgeometry.objects.axisymmetric import (
    AxisymmetricShape,
    CappedAxisymmetricShape,
)
from simgeometry.shapes import Shape2D, Spacing, _component_major, _distribute


def _semi_axes(apex_radius: float, half_angle: float) -> tuple[float, float]:
    """The semi-axes ``(a, b)`` of the hyperbola of a tip, ``half_angle`` in degrees."""
    if not apex_radius > 0:
        raise ValueError("apex_radius must be positive")
    if not 0 < half_angle < 90:
        raise ValueError("half_angle must be between 0 and 90 degrees")
    slope = float(np.tan(np.radians(half_angle)))
    return apex_radius / slope**2, apex_radius / slope


def _half_angle_facing(apex_radius: float, gap: float) -> float:
    """The half-angle (degrees) of the tip whose centre plane is ``gap`` from its apex."""
    if not (apex_radius > 0 and gap > 0):
        raise ValueError("apex_radius and gap must be positive")
    return float(np.degrees(np.arctan(np.sqrt(apex_radius / gap))))


class _HyperbolicProfile:
    """The profile of a tip: ``rho(u) = k sqrt(u^2 + 2 a u)``, ``u`` behind the apex."""

    def __init__(self, apex_radius: float, half_angle: float, height: float) -> None:
        if not height > 0:
            raise ValueError("The tip needs a positive height")
        self.apex_radius = float(apex_radius)
        self.half_angle = float(half_angle)
        self.a, self.b = _semi_axes(self.apex_radius, self.half_angle)
        self.slope = self.b / self.a
        self.height = float(height)

    def radius(self, depth):
        """The radius of the tip at ``depth`` behind the apex, ``0 <= depth <= height``."""
        return self.slope * np.sqrt(depth * depth + 2.0 * self.a * depth)

    @property
    def base_radius(self) -> float:
        """The radius of the base disc."""
        return float(self.radius(self.height))

    def depth_of_slope(self, slope: float) -> float:
        """The depth where ``d rho / d u = slope``, clipped to the tip (0 if never)."""
        if slope <= self.slope:
            return self.height
        w = self.a * slope / np.sqrt(slope * slope - self.slope * self.slope)
        return float(np.clip(w - self.a, 0.0, self.height))

    def volume(self) -> float:
        """The volume of the solid of revolution."""
        h = self.height
        return float(np.pi * self.slope**2 * (h**3 / 3.0 + self.a * h**2))

    def lateral_area(self) -> float:
        """The area of the curved surface of the solid of revolution."""
        k, a = self.slope, self.a
        c = 1.0 + k * k

        def primitive(w):
            root = np.sqrt(c * w * w - a * a)
            return 0.5 * w * root - a * a / (2 * np.sqrt(c)) * np.log(
                np.sqrt(c) * w + root
            )

        return float(2 * np.pi * k * (primitive(a + self.height) - primitive(a)))

    def _arc(self, samples: int = 2049) -> tuple[np.ndarray, np.ndarray]:
        """Hyperbolic parameters along the arc and the arc length at each."""
        top = float(np.arcsinh(self.base_radius / self.b))
        t = np.linspace(0.0, top, samples)
        speed = np.hypot(self.a * np.sinh(t), self.b * np.cosh(t))
        length = np.concatenate(
            ([0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(t)))
        )
        return t, length

    def arc_length(self) -> float:
        """The length of the arc from the apex to the base rim, in the profile plane."""
        return float(self._arc()[1][-1])

    def outline(self, max_spacing: Spacing | None) -> tuple[np.ndarray, np.ndarray]:
        """``(depth, across)`` vertices of the closed profile: the arc from the base rim
        at ``across < 0`` over the apex (without the rim at ``across > 0``), then the
        base edge from that rim (without the first one).

        Without ``max_spacing``, 128 arc vertices uniform in the hyperbolic parameter,
        which places them finer at the apex.
        """
        t, length = self._arc()
        total = float(length[-1])

        def point(param):
            return np.stack((self.a * np.cosh(param) - self.a, self.b * np.sinh(param)))

        def half(fraction):
            """Points from the apex to the rim at ``across > 0``, at uniform arc length."""
            return point(np.interp(np.asarray(fraction) * total, length, t))

        def base(fraction):
            across = (1.0 - 2.0 * np.asarray(fraction)) * self.base_radius
            return np.stack((np.full_like(across, self.height), across))

        if max_spacing is None:
            upper = point(np.linspace(0.0, t[-1], 65)[:-1])
            edge = base(np.zeros(1))
        else:
            upper = half(_distribute(half, total, max_spacing, min_points=2))
            edge = base(_distribute(base, 2.0 * self.base_radius, max_spacing))
        # the rim at across < 0, the lower half up to the apex, then the upper half
        lower = upper[:, :0:-1] * np.array([[1.0], [-1.0]])
        rim = np.array([[self.height], [-self.base_radius]])
        return np.concatenate((rim, lower, upper), axis=1), edge


@method(
    equations={
        "profile": r"\rho(u) = \tan\theta\,\sqrt{u^2 + 2 a u}, \quad 0 \le u \le h, \qquad a = \frac{R}{\tan^2\theta}, \quad b = \frac{R}{\tan\theta}",
        "multiplier": r"F(\lambda) = \frac{a^2 x_0^2}{(a^2 + \lambda)^2} - \frac{b^2 \rho_0^2}{(b^2 - \lambda)^2} - 1 = 0, \qquad q = \Big(\frac{a^2 x_0}{a^2 + \lambda}, \frac{b^2 \rho_0}{b^2 - \lambda}\Big)",
        "level_set": r"\phi = \pm \min\big(|p - q_\mathrm{arc}|,\ |p - q_\mathrm{base}|\big), \qquad x_0 = a + u_0",
        "plane": r"\text{the plane } x = 0 \text{ lies } a = \frac{R}{\tan^2\theta} \text{ in front of the apex}",
    },
    assumptions=(
        r"the apex at `apex` with radius of curvature $R$; the sheet $x^2/a^2 - \rho^2/b^2 = 1$ approaches the cone of half-angle $\theta$; cut off by the base plane at depth $h = |\mathrm{apex} - \mathrm{base}|$",
        r"$\lambda$ on $(-a^2, b^2)$ for $x_0 > 0$, where $F$ is monotone, and on $(-\infty, -a^2)$ for $x_0 < 0$, unique since the inside of a sheet is convex; safeguarded Newton steps to round-off",
        r"$q_\mathrm{arc}$ clamped to the base rim: the squared distance along the arc has one critical point on the point's side; on the axis, the apex or, beyond its centre of curvature, the ring of nearest points",
        r"$\phi$ is the exact signed distance; the plane $x = 0$ is the counter-electrode of the analytic hyperboloid-plane field (prolate spheroidal coordinates, $\eta_0 = \cos\theta$)",
    ),
    references=(
        "[Eberly, distance from a point to a hyperbola](https://www.geometrictools.com/Documentation/DistancePointEllipseEllipsoid.pdf)",
    ),
    components=(AxisymmetricShape,),
)
class EmitterTip(CappedAxisymmetricShape):
    """The tip of an electrospray or field emitter: a cone with a hyperboloidal apex.

    The surface is a sheet of a hyperboloid of revolution with its apex at ``apex``,
    radius of curvature ``apex_radius`` there, approaching the cone of half-angle
    ``half_angle`` (degrees) away from it. It is cut off by the plane through ``base``
    normal to the axis, which runs from ``base`` to ``apex``. The `level_set` is the
    exact signed distance.

    The hyperboloid opposite the plane through its centre, ``plane_distance`` in front
    of the apex, is the classic emitter geometry with an analytic vacuum field;
    `facing_plane` builds the tip for a given gap.

    Example
    -------
    A tip of 10 µm apex radius and 30° half-angle, 500 µm high, pointing along z::

        tip = EmitterTip((0, 0, 0), (0, 0, 500e-6), 10e-6, 30.0)
    """

    def _bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """The exact box: per coordinate, the apex, the base rim or the point of the
        curved surface where its tangent is normal to that coordinate."""
        profile = self._profile
        apex = np.asarray(self.end)
        lower, upper = np.empty(3), np.empty(3)
        for k in range(3):
            along = float(self._axis[k])
            across = float(np.sqrt(max(1.0 - along * along, 0.0)))
            depths = [0.0, profile.height]
            if across > 0.0:
                depths.append(profile.depth_of_slope(abs(along) / across))
            depth = np.asarray(depths)
            centre = apex[k] - depth * along
            radius = profile.radius(depth) * across
            lower[k] = float(np.min(centre - radius))
            upper[k] = float(np.max(centre + radius))
        return tuple(float(v) for v in lower), tuple(float(v) for v in upper)

    def __init__(
        self,
        base: BoundsLike,
        apex: BoundsLike,
        apex_radius: float,
        half_angle: float,
        bc: ConfigValue = None,
        inverted: bool = False,
    ) -> None:
        """
        Initialize an emitter tip.

        Parameters:
        base (list or tuple): Centre of the base disc.
        apex (list or tuple): The apex of the tip.
        apex_radius (float): Radius of curvature at the apex, positive.
        half_angle (float): Half-angle of the asymptotic cone in degrees, in (0, 90).
        bc (optional): Boundary condition information.
        inverted (bool, optional): Cover everything except the tip.
        """
        self._set_ends(base, apex)
        self._profile = _HyperbolicProfile(apex_radius, half_angle, self.length)
        self._bc = bc
        self._inverted = bool(inverted)
        super().__init__(*self._bounds())

    @classmethod
    def facing_plane(
        cls,
        base: BoundsLike,
        apex: BoundsLike,
        apex_radius: float,
        gap: float,
        bc: ConfigValue = None,
        inverted: bool = False,
    ) -> EmitterTip:
        """The tip whose hyperboloid's centre plane is ``gap`` in front of the apex.

        The half-angle is ``atan(sqrt(apex_radius / gap))``: opposite a plane at that
        distance, its vacuum field is the analytic hyperboloid-plane field.
        """
        half_angle = _half_angle_facing(apex_radius, gap)
        return cls(base, apex, apex_radius, half_angle, bc=bc, inverted=inverted)

    @property
    def base(self) -> tuple[float, float, float]:
        """The centre of the base disc."""
        return self.start

    @property
    def apex(self) -> tuple[float, float, float]:
        """The apex of the tip."""
        return self.end

    @property
    def apex_radius(self) -> float:
        """The radius of curvature at the apex."""
        return self._profile.apex_radius

    @property
    def half_angle(self) -> float:
        """The half-angle of the asymptotic cone, in degrees."""
        return self._profile.half_angle

    @property
    def base_radius(self) -> float:
        """The radius of the base disc."""
        return self._profile.base_radius

    @property
    def plane_distance(self) -> float:
        """The distance from the apex to the centre plane of the hyperboloid."""
        return self._profile.a

    def _end_radii(self) -> tuple[float, float]:
        return self.base_radius, 0.0

    def copy(self) -> EmitterTip:
        """Create a copy of the tip."""
        return EmitterTip(
            self.base,
            self.apex,
            self.apex_radius,
            self.half_angle,
            bc=self._bc,
            inverted=self._inverted,
        )

    def _inside(self, s: Array, rho2: Array) -> Array:
        profile = self._profile
        x = profile.a + (self._half_length - s)
        return (
            (s >= -self._half_length)
            & (x > 0.0)
            & ((x / profile.a) ** 2 - rho2 / profile.b**2 >= 1.0)
        )

    def _profile_distance(self, s: Array, rho: Array) -> Array:
        profile = self._profile
        return hyperboloid_tip_distance(
            rho, self._half_length - s, profile.a, profile.b, profile.height
        )

    def volume(self) -> float:
        """Calculate the volume of the tip."""
        return self._profile.volume()

    def surface_area(self) -> float:
        """Calculate the surface area of the tip, with its base disc."""
        return self._profile.lateral_area() + np.pi * self.base_radius**2


@method(
    equations={
        "profile": r"|c_\perp| \le \tan\theta\,\sqrt{u^2 + 2 a u}, \quad 0 \le u \le h, \qquad a = \frac{R}{\tan^2\theta}",
        "level_set": r"\phi(p) = \phi_\mathrm{tip}(|c_\perp|, u), \qquad u = (\mathrm{apex} - p_\parallel)\,\operatorname{sign}(\mathrm{apex} - \mathrm{base})",
    },
    assumptions=(
        r"the beam axis along coordinate `axis`, the centre line at `position` in the other coordinate; $c_\perp$ the distance from it, $u$ the depth behind the apex",
        r"the slice through the axis of `EmitterTip`, and its $(x, r)$ profile for axisymmetric codes; $\phi_\mathrm{tip}$ is the exact distance of that profile",
        "the outline samples the arc at uniform arc length with `max_spacing`, uniformly in the hyperbolic parameter (finer at the apex) without; the base is an exact edge",
    ),
    components=(EmitterTip,),
)
class EmitterTip2D(Shape2D):
    """An emitter tip in a plane through its axis: a hyperbolic profile on a base edge.

    The 2D counterpart of `EmitterTip`, with the conventions of `Aperture2D`: the tip
    lies along coordinate ``axis`` (0 for x, 1 for y) on the centre line where the
    other coordinate equals ``position``, from its base at axial coordinate ``base``
    to its apex at ``apex`` (pointing toward larger or smaller coordinates). Read as
    ``(x, r)`` with ``position = 0`` it is the profile of the axisymmetric tip. The
    `level_set` is the exact signed distance.

    Example
    -------
    The ``(x, r)`` profile of a tip of 10 µm apex radius and 30° half-angle, apex at
    x = 500 µm::

        tip = EmitterTip2D(0, 0.0, 0.0, 500e-6, 10e-6, 30.0)
    """

    has_level_set = True
    level_set_exact = True

    def _bounds(self) -> tuple[tuple[float, float], tuple[float, float]]:
        axial = (min(self._base, self._apex), max(self._base, self._apex))
        rim = self.base_radius
        across = (self._position - rim, self._position + rim)
        if self.axis == 0:
            return (axial[0], across[0]), (axial[1], across[1])
        return (across[0], axial[0]), (across[1], axial[1])

    def __init__(
        self,
        axis: int,
        position: float,
        base: float,
        apex: float,
        apex_radius: float,
        half_angle: float,
        bc: ConfigValue = None,
        inverted: bool = False,
    ) -> None:
        """
        Initialize a 2D emitter tip.

        Parameters:
            axis (int): The tip's axis, 0 (along x) or 1 (along y).
            position (float): The centre line: the coordinate across the axis,
                ``y`` for ``axis=0`` and ``x`` for ``axis=1``.
            base (float): Axial coordinate of the base edge.
            apex (float): Axial coordinate of the apex.
            apex_radius (float): Radius of curvature at the apex, positive.
            half_angle (float): Half-angle of the asymptotes in degrees, in (0, 90).
            bc (optional): Boundary condition information.
            inverted (bool, optional): Cover everything except the tip.
        """
        if axis not in (0, 1):
            raise ValueError("axis must be 0 or 1")
        self.axis = int(axis)
        self._position = float(position)
        self._base = float(base)
        self._apex = float(apex)
        self._profile = _HyperbolicProfile(
            apex_radius, half_angle, abs(self._apex - self._base)
        )
        self._bc = bc
        self._inverted = bool(inverted)
        super().__init__(*self._bounds())

    @classmethod
    def facing_plane(
        cls,
        axis: int,
        position: float,
        base: float,
        apex: float,
        apex_radius: float,
        gap: float,
        bc: ConfigValue = None,
        inverted: bool = False,
    ) -> EmitterTip2D:
        """The tip whose hyperbola's centre line is ``gap`` in front of the apex.

        The 2D counterpart of `EmitterTip.facing_plane`.
        """
        half_angle = _half_angle_facing(apex_radius, gap)
        return cls(
            axis,
            position,
            base,
            apex,
            apex_radius,
            half_angle,
            bc=bc,
            inverted=inverted,
        )

    @property
    def position(self) -> float:
        """The centre line's coordinate across the axis."""
        return self._position

    @property
    def base(self) -> float:
        """The axial coordinate of the base edge."""
        return self._base

    @property
    def apex(self) -> float:
        """The axial coordinate of the apex."""
        return self._apex

    @property
    def apex_radius(self) -> float:
        """The radius of curvature at the apex."""
        return self._profile.apex_radius

    @property
    def half_angle(self) -> float:
        """The half-angle of the asymptotes, in degrees."""
        return self._profile.half_angle

    @property
    def base_radius(self) -> float:
        """The half-width of the base edge."""
        return self._profile.base_radius

    @property
    def plane_distance(self) -> float:
        """The distance from the apex to the centre line of the hyperbola."""
        return self._profile.a

    @property
    def _direction(self) -> float:
        """+1 if the apex is at the larger axial coordinate, -1 otherwise."""
        return 1.0 if self._apex >= self._base else -1.0

    def _depth_across(self, points: Array) -> tuple[Array, Array]:
        """The depth behind the apex and the distance from the centre line."""
        depth = (self._apex - points[self.axis]) * self._direction
        across = xp.abs(points[1 - self.axis] - self._position)
        return depth, across

    def copy(self) -> EmitterTip2D:
        """Create a copy of the tip."""
        return EmitterTip2D(
            self.axis,
            self._position,
            self._base,
            self._apex,
            self.apex_radius,
            self.half_angle,
            bc=self._bc,
            inverted=self._inverted,
        )

    def translate(self, offset: tuple[float, float]) -> None:
        """
        Translate the tip by the given offset.

        Parameters:
            offset (tuple): (dx, dy) translation vector.
        """
        along, across = float(offset[self.axis]), float(offset[1 - self.axis])
        self._base += along
        self._apex += along
        self._position += across
        self.set_bounding_box(*self._bounds())

    def mirror(self, axis: int, position: float) -> None:
        """
        Mirror the tip across the line where coordinate ``axis`` is ``position``.

        Parameters:
            axis (int): Axis index (0 for x-axis, 1 for y-axis).
            position (float): Position along the axis to mirror.
        """
        if axis not in (0, 1):
            raise ValueError("Axis must be 0 (x-axis) or 1 (y-axis).")
        if axis == self.axis:
            self._base = 2 * position - self._base
            self._apex = 2 * position - self._apex
        else:
            self._position = 2 * position - self._position
        self.set_bounding_box(*self._bounds())

    def contains(self, coords: Array) -> bool:
        """
        Check if the given coordinates are inside the tip.

        Parameters:
        coords (list or tuple): Coordinates (x, y).

        Returns:
        bool: True if the point is inside the tip, False otherwise.
        """
        point = xp.asarray(coords, dtype=float).reshape(2, 1)
        return bool(xp.to_numpy(self.contains_points(point))[0])

    def contains_points(self, points: Array) -> Array:
        """Vectorised `contains`: a mask of the ``(2, n)`` points inside."""
        points = _component_major(points, 2)
        depth, across = self._depth_across(points)
        profile = self._profile
        x = profile.a + depth
        inside = (
            (depth <= profile.height)
            & (x > 0.0)
            & ((x / profile.a) ** 2 - (across / profile.b) ** 2 >= 1.0)
        )
        return ~inside if self.inverted else inside

    def _level_set(self, points: Array) -> Array:
        """Exact signed distance to the tip."""
        depth, across = self._depth_across(points)
        profile = self._profile
        return hyperboloid_tip_distance(
            across, depth, profile.a, profile.b, profile.height
        )

    def _outline_loops(self, max_spacing: Spacing | None) -> list[np.ndarray]:
        """One loop: the arc at uniform arc length and the base edge."""
        arc, edge = self._profile.outline(max_spacing)
        depth_across = np.concatenate((arc, edge), axis=1)
        axial = self._apex - self._direction * depth_across[0]
        across = self._position + depth_across[1]
        loop = (axial, across) if self.axis == 0 else (across, axial)
        return [np.stack(loop)]

    def area(self) -> float:
        """The area of the tip's profile."""
        k, a, h = self._profile.slope, self._profile.a, self._profile.height
        # 2 * integral of k sqrt(w^2 - a^2) dw over w from a to a + h
        w = a + h
        root = np.sqrt(w * w - a * a)
        return float(k * (w * root - a * a * np.log((w + root) / a)))
