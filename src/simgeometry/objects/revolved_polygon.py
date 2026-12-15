"""A closed polygon in the meridian plane revolved about the z axis.

`RevolvedPolygon` is the solid a polygon ``(R, Z)`` sweeps out about ``x = y = 0``:
a cross-section of a tokamak's plasma boundary or first wall, a cone, a
cylinder, an annulus. `contains_points` reduces a Cartesian point to ``(R, Z)``
and tests the polygon; `crossings` is analytic for every straight segment.
"""

from __future__ import annotations

from typing import Any

import cunumpy as xp
import numpy as np

from simgeometry._types import Array
from simgeometry.objects.polygon import Polygon
from simgeometry.shapes import Shape3D, _component_major

__all__ = ["RevolvedPolygon"]


class RevolvedPolygon(Shape3D):
    """The solid of revolution of a closed ``(R, Z)`` polygon about the z axis.

    Args:
        vertices: ``(n, 2)`` vertices ``(R, Z)`` with ``R >= 0``, in any order
            (counterclockwise is used internally for outward normals).
        bc: Optional boundary-condition information.
        inverted: Cover everything outside the revolved polygon.
    """

    has_level_set = True
    level_set_exact = True

    def __init__(
        self,
        vertices: Array,
        bc: Any = None,
        inverted: bool = False,
    ) -> None:
        """Validate the polygon and store its edges in counterclockwise order."""
        vertices = np.asarray(
            xp.to_numpy(xp.asarray(vertices, dtype=float)), dtype=float
        )
        if vertices.ndim != 2 or vertices.shape[1] != 2 or vertices.shape[0] < 3:
            raise ValueError(
                "a meridian polygon needs vertices of shape (n, 2), n >= 3"
            )
        if np.any(vertices[:, 0] < 0.0):
            raise ValueError("the meridian polygon must have R >= 0")
        signed_area = 0.5 * np.sum(
            vertices[:, 0] * np.roll(vertices[:, 1], -1)
            - np.roll(vertices[:, 0], -1) * vertices[:, 1]
        )
        if signed_area == 0.0:
            raise ValueError("the meridian polygon has zero area")
        if signed_area < 0.0:
            vertices = vertices[::-1].copy()
        self._vertices = vertices
        self._bc = bc
        self._inverted = bool(inverted)
        self._polygon = Polygon(vertices=np.asarray(vertices, dtype=float))
        r_max = float(vertices[:, 0].max())
        z_min, z_max = float(vertices[:, 1].min()), float(vertices[:, 1].max())
        super().__init__((-r_max, -r_max, z_min), (r_max, r_max, z_max))
        self._edges = np.stack(
            [vertices, np.roll(vertices, -1, axis=0)], axis=1
        )  # (n, 2 vertices, 2 coords)

    @property
    def vertices(self) -> np.ndarray:
        """The meridian vertices ``(n, 2)`` in counterclockwise order."""
        return self._vertices

    def copy(self) -> RevolvedPolygon:
        """Return a copy of the revolved polygon."""
        return RevolvedPolygon(
            self._vertices.copy(), bc=self._bc, inverted=self._inverted
        )

    def translate(self, offset: tuple[float, float, float]) -> None:
        """Translate the polygon radially and axially? Only axial translation keeps the axis.

        Raises:
            ValueError: If the radial offset is nonzero.
        """
        dx, dy, dz = (float(v) for v in offset)
        if abs(dx) > 0.0 or abs(dy) > 0.0:
            raise ValueError("a revolved polygon translates only along the z axis")
        self._vertices = self._vertices + np.array([0.0, dz])
        self._polygon = Polygon(vertices=np.asarray(self._vertices, dtype=float))
        self._edges = np.stack(
            [self._vertices, np.roll(self._vertices, -1, axis=0)], axis=1
        )
        r_max = float(self._vertices[:, 0].max())
        z_min, z_max = (
            float(self._vertices[:, 1].min()),
            float(self._vertices[:, 1].max()),
        )
        self.set_bounding_box((-r_max, -r_max, z_min), (r_max, r_max, z_max))

    def mirror(self, axis: int, position: float) -> None:
        """Mirror the meridian polygon across a plane normal to an axis."""
        if axis < 0 or axis > 2:
            raise ValueError("Axis must be 0 (x-axis), 1 (y-axis), or 2 (z-axis).")
        if axis in (0, 1):
            raise ValueError(
                "mirroring a revolved polygon about x or y changes its axis"
            )
        self.translate((0.0, 0.0, 2.0 * float(position)))

    def contains_points(self, points: Array) -> Array:
        """Vectorised `contains`: a mask of the ``(3, n)`` points inside."""
        points = _component_major(points, 3)
        r = xp.sqrt(points[0] ** 2 + points[1] ** 2)
        inside = self._polygon.contains_points(xp.stack([r, points[2]]))
        return ~inside if self._inverted else inside

    def contains(self, coords: Array) -> bool:
        """Check whether one Cartesian point is inside."""
        point = xp.asarray(coords, dtype=float).reshape(3, 1)
        return bool(xp.to_numpy(self.contains_points(point))[0])

    def _level_set(self, points: Array) -> Array:
        """The 2D polygon level set at ``(sqrt(x^2 + y^2), z)``."""
        points = _component_major(points, 3)
        r = xp.sqrt(points[0] ** 2 + points[1] ** 2)
        return self._polygon._level_set(xp.stack([r, points[2]]))

    def volume(self) -> float:
        """Volume of the solid of revolution (Pappus: ``2 pi R_c A``)."""
        v = self._vertices
        nxt = np.roll(v, -1, axis=0)
        cross = v[:, 0] * nxt[:, 1] - nxt[:, 0] * v[:, 1]
        area = 0.5 * float(cross.sum())
        centroid_r = float(((v[:, 0] + nxt[:, 0]) * cross).sum() / (6.0 * area))
        return float(2.0 * np.pi * area * centroid_r)

    def surface_area(self) -> float:
        """Area of the revolved boundary."""
        first, second = self._edges[:, 0], self._edges[:, 1]
        length = np.hypot(second[:, 0] - first[:, 0], second[:, 1] - first[:, 1])
        mean_r = 0.5 * (first[:, 0] + second[:, 0])
        return float(2.0 * np.pi * np.sum(mean_r * length))

    def _first_crossing(
        self, a: Array, d: Array, start_tolerance: float
    ) -> tuple[Array, Array]:
        """First crossing of each step with the revolved surface, analytically.

        Every polygon edge revolved is a cone, cylinder or plane; the intersection
        of the line with it reduces to a quadratic in the step fraction.
        """
        a = xp.asarray(a, dtype=float)
        d = xp.asarray(d, dtype=float)
        n = a.shape[1]
        ax, ay, az = a[0], a[1], a[2]
        dx, dy, dz = d[0], d[1], d[2]
        a0 = ax * ax + ay * ay
        a1 = 2.0 * (ax * dx + ay * dy)
        a2 = dx * dx + dy * dy
        best = xp.full(n, xp.inf)
        normal = xp.full((3, n), xp.nan)
        for edge in self._edges:
            (r1, z1), (r2, z2) = edge
            dr, dz_e = r2 - r1, z2 - z1
            length = float(np.hypot(dr, dz_e))
            if length == 0.0:
                continue
            nr = dz_e / length
            nz = -dr / length
            b0 = -nr * r1 + nz * (az - z1)
            b1 = nz * dz
            if abs(nr) <= 1.0e-15:
                # horizontal meridian edge: a circle of radius r1/r2 at z = z1..z2
                moving = xp.abs(dz) > 1.0e-15
                t = xp.where(moving, (z1 - az) / xp.where(moving, dz, 1.0), xp.inf)
                valid = moving & xp.isfinite(t) & (t > start_tolerance) & (t <= 1.0)
                r_hit = xp.sqrt((ax + t * dx) ** 2 + (ay + t * dy) ** 2)
                r_lo, r_hi = min(r1, r2), max(r1, r2)
                tol_r = 1.0e-10 * max(r_hi, 1.0)
                valid &= (r_hit >= r_lo - tol_r) & (r_hit <= r_hi + tol_r)
                nx = xp.zeros_like(t)
                ny = xp.zeros_like(t)
                nz_hit = xp.full_like(t, nz)
                take = valid & (t < best)
                best = xp.where(take, t, best)
                normal = xp.where(
                    take[None, :],
                    xp.stack([nx, ny, nz_hit]),
                    normal,
                )
                continue
            # sign condition: nr*sqrt(q2) + b0 + b1*t = 0; square it
            quad_a = nr * nr * a2 - b1 * b1
            quad_b = nr * nr * a1 - 2.0 * b0 * b1
            quad_c = nr * nr * a0 - b0 * b0
            tiny = 1.0e-14
            candidates = []
            linear = xp.abs(quad_a) <= tiny * (xp.abs(quad_b) + xp.abs(quad_c) + 1.0)
            if bool(xp.any(~linear)):
                disc = quad_b * quad_b - 4.0 * quad_a * quad_c
                scale = quad_b * quad_b + xp.abs(4.0 * quad_a * quad_c) + 1.0e-300
                proper = (~linear) & (disc > 1.0e-14 * scale)
                root = xp.sqrt(xp.where(proper, disc, 0.0))
                safe_a = xp.where(proper, 2.0 * quad_a, 1.0)
                candidates.append(xp.where(proper, (-quad_b - root) / safe_a, xp.inf))
                candidates.append(xp.where(proper, (-quad_b + root) / safe_a, xp.inf))
            lin = linear & (xp.abs(quad_b) > 1.0e-15)
            candidates.append(
                xp.where(lin, -quad_c / xp.where(lin, quad_b, 1.0), xp.inf)
            )
            for t in candidates:
                valid = xp.isfinite(t) & (t > start_tolerance) & (t <= 1.0) & (t < best)
                if not bool(xp.any(valid)):
                    continue
                safe_t = xp.where(valid, t, 0.0)
                x = ax + safe_t * dx
                y = ay + safe_t * dy
                z = az + safe_t * dz
                r_hit = xp.sqrt(x * x + y * y)
                residual = nr * r_hit + b0 + b1 * safe_t
                scale_r = xp.abs(nr) * r_hit + xp.abs(b0 + b1 * safe_t) + 1.0e-12
                valid &= xp.abs(residual) <= 1.0e-7 * scale_r
                # the point must lie on this edge segment
                u = ((r_hit - r1) * dr + (z - z1) * dz_e) / (length * length)
                valid &= (u >= -1.0e-9) & (u <= 1.0 + 1.0e-9)
                if not bool(xp.any(valid)):
                    continue
                safe_r = xp.where(r_hit > 1.0e-12, r_hit, 1.0)
                nx = xp.where(r_hit > 1.0e-12, nr * x / safe_r, 0.0)
                ny = xp.where(r_hit > 1.0e-12, nr * y / safe_r, 0.0)
                nz_hit = xp.full_like(t, nz)
                norm = xp.sqrt(nx * nx + ny * ny + nz_hit * nz_hit)
                norm = xp.where(norm > 0.0, norm, 1.0)
                nx, ny, nz_hit = nx / norm, ny / norm, nz_hit / norm
                take = valid & (t < best)
                best = xp.where(take, t, best)
                normal = xp.where(
                    take[None, :],
                    xp.stack([nx, ny, nz_hit]),
                    normal,
                )
        return best, normal
