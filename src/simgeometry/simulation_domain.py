"""Simulation domain helpers for geometry, grids, and simulation domains."""

from __future__ import annotations

from typing import Any

import cunumpy as xp
import scope_profiler as sp
from maybempi import MPI
from methodcard import method
from mpiarray.boundingbox import BoundingBox
from mpiarray.grid import Grid

from simgeometry._particle_boundaries import apply_particle_boundaries
from simgeometry._profiling import _PROFILE_TAGS
from simgeometry._types import Array, ConfigValue
from simgeometry.shapes import Shape

# The particle boundaries ``apply_bc_arrays`` knows.
_PARTICLE_BC_TYPES = ("kill", "reflect", "periodic", "reinject")


#: The ``apply_particle_boundaries`` kernel's code of each particle boundary type.
PARTICLE_BOUNDARY_CODES = {"kill": 0, "reflect": 1, "periodic": 2, "reinject": 3}


class SimulationDomain(BoundingBox):
    """Class representing the simulation domain with boundary conditions."""

    boundary_kernel = staticmethod(apply_particle_boundaries)

    def _has_reinject_face(self, particle_bcs: Any | None) -> bool:
        """Return whether any face of ``particle_bcs`` reinjects markers."""
        if particle_bcs is None:
            return False
        return any(
            particle_bcs.get_bc(dir=dim, side=side).bc_type == "reinject"
            for dim in self._dimensions
            for side in ("min", "max")
        )

    def __init__(
        self,
        ndim: int,
        lower_bound: tuple,
        upper_bound: tuple,
        num_gridpoints: int | tuple[int, ...],
        objects: list[Shape] | None = None,
        bcs_field: Any | None = None,
        bcs_particles: Any | None = None,
        comm: MPI.Comm | None = None,
        domain_decomposition: ConfigValue = None,
        injection_zone: BoundingBox | None = None,
    ) -> None:
        """Initialize the simulation domain with its grid, objects and boundary conditions.

        ``bcs_field`` and ``bcs_particles`` give the condition of each face through
        ``get_bc(dir, side).bc_type``; a periodic field axis makes the grid periodic there.
        ``injection_zone`` is where markers crossing a ``"reinject"`` face reappear; a domain
        with such a face needs one.
        """
        # A periodic field axis has ``n`` cells over the length (its last node
        # neighbours its first); the grid, and everything deposited on or
        # gathered from it, must use that node layout.
        axis_names = ["x", "y", "z"][:ndim]
        periodic = tuple(
            bcs_field is not None
            and bcs_field.get_bc(dir=axis, side="min").bc_type == "periodic"
            for axis in axis_names
        )
        super().__init__(
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            comm=comm,
            domain_decomposition=domain_decomposition,
            periodic=periodic,
        )
        if objects is None:
            objects = []
        self._objects = objects
        self._dimensions = ["x", "y", "z"][: self.ndim]
        self._bcs_field = bcs_field
        self._bcs_particles = bcs_particles

        if self.bcs_particles is not None:
            for dim in self._dimensions:
                for side in ("min", "max"):
                    bc_type = self.bcs_particles.get_bc(dir=dim, side=side).bc_type
                    if bc_type not in _PARTICLE_BC_TYPES:
                        raise ValueError(
                            f"Unknown particle boundary {bc_type!r} on {dim} {side}; "
                            f"expected one of {_PARTICLE_BC_TYPES}.",
                        )

        self.injection_zone = injection_zone
        if injection_zone is None and self._has_reinject_face(self.bcs_particles):
            raise ValueError(
                "a reinject particle boundary needs an injection_zone for the markers"
            )

        self.grid = Grid(
            ndim=ndim,
            lower_bound=self.lower_bound,
            upper_bound=upper_bound,
            num_gridpoints=num_gridpoints,
            comm=comm,
            domain_decomposition=domain_decomposition,
            periodic=periodic,
        )

    @classmethod
    def from_params(
        cls,
        grid: Any,
        *,
        objects: list[Shape] | None = None,
        bcs_field: Any | None = None,
        bcs_particles: Any | None = None,
        comm: MPI.Comm | None = None,
        domain_decomposition: ConfigValue = None,
        injection_zone: BoundingBox | None = None,
    ) -> SimulationDomain:
        """Build the domain of a declared grid: anything with ``ndim``, ``lower_bound``,
        ``upper_bound`` and ``num_gridpoints`` (``mpiarray.grid.GridParams``, which
        plasma-params' ``UniformGrid`` satisfies).

        ``domain_decomposition`` defaults to the grid's own, if it has one.
        """
        if domain_decomposition is None:
            domain_decomposition = getattr(grid, "domain_decomposition", None)
        return cls(
            ndim=grid.ndim,
            lower_bound=grid.lower_bound,
            upper_bound=grid.upper_bound,
            num_gridpoints=grid.num_gridpoints,
            objects=objects,
            bcs_field=bcs_field,
            bcs_particles=bcs_particles,
            comm=comm,
            domain_decomposition=domain_decomposition,
            injection_zone=injection_zone,
        )

    @property
    def objects(self) -> list[Shape]:
        """Return objects embedded in the domain."""
        return self._objects

    def plot(
        self,
        ax: Any = None,
        show_grid: bool = False,
        objects: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Draw the domain outline, its grid lines and its objects into ``ax``.

        Keyword arguments style the outline (``color``, ``linewidth``, ...).
        Returns the axes. Draw a field first with ``field.plot(ax=ax)``.
        """
        if self.ndim == 3 or any(axis in kwargs for axis in ("x", "y", "z")):
            from simgeometry.collection import GeometryCollection

            geometry = (
                self.geometry
                if objects
                else GeometryCollection({}, bounds=(self.lower_bound, self.upper_bound))
            )
            return geometry.show(
                ax=ax, grid=self.grid if show_grid else None, display=False, **kwargs
            )
        from simgeometry.plotting import draw_domain

        return draw_domain(self, ax=ax, show_grid=show_grid, objects=objects, **kwargs)

    @property
    def geometry(self):
        """Named geometry view using the domain bounds and current objects."""
        from simgeometry.collection import GeometryCollection

        return GeometryCollection(
            self.objects, bounds=(self.lower_bound, self.upper_bound)
        )

    def evaluate(self, *args, **kwargs):
        """Evaluate object labels on the domain grid or requested coordinates."""
        if "grid" not in kwargs and "bounds" not in kwargs:
            kwargs["grid"] = self.grid
        return self.geometry.evaluate(*args, **kwargs)

    def slice(self, **kwargs):
        """Return a queryable section through the domain objects."""
        return self.geometry.slice(**kwargs)

    def show(self, **kwargs):
        """Display objects, optionally with grid lines or a coordinate slice."""
        if kwargs.get("grid") is True:
            kwargs["grid"] = self.grid
        return self.geometry.show(**kwargs)

    def show_3d(self, **kwargs):
        """Display the domain objects as 3D surfaces."""
        if kwargs.get("grid") is True:
            kwargs["grid"] = self.grid
        return self.geometry.show_3d(**kwargs)

    def cut_edges(self, grid=None, **kwargs):
        """Geometry of object intersections with grid edges, without clamping."""
        return self.geometry.cut_edges(self.grid if grid is None else grid, **kwargs)

    def diagnose(self, grid=None, **kwargs):
        """Inspect object overlaps and resolution on the domain grid."""
        return self.geometry.diagnose(self.grid if grid is None else grid, **kwargs)

    def cell_fractions(self, grid=None, **kwargs):
        """Approximate solid volume and face-area fractions on the domain grid."""
        return self.geometry.cell_fractions(
            self.grid if grid is None else grid, **kwargs
        )

    @property
    def bcs_field(self) -> Any | None:
        """Return field boundary conditions."""
        return self._bcs_field

    @property
    def bcs_particles(self) -> Any | None:
        """Return particle boundary conditions."""
        return self._bcs_particles

    def particle_boundary_type(
        self,
        dir: int,
        side: str,
        particle_bcs: Any | None = None,
    ) -> str:
        """Return the particle boundary type for one axis side."""
        particle_bcs = particle_bcs or self.bcs_particles
        if particle_bcs is None:
            raise ValueError("No particle boundary conditions are configured")
        return particle_bcs.get_bc(
            dir=self._dimensions[dir],
            side=side,
        ).bc_type

    def particle_boundary_codes(
        self, particle_bcs: Any | None = None
    ) -> tuple[Array, Array]:
        """The kernel codes of the lower and upper side of every axis (int64 arrays).

        ``PARTICLE_BOUNDARY_CODES``: 0 kill, 1 reflect, 2 periodic, 3 reinject,
        as ``apply_particle_boundaries`` and the fused pushes take them.
        """
        return tuple(
            xp.asarray(
                [
                    PARTICLE_BOUNDARY_CODES[
                        self.particle_boundary_type(axis, side, particle_bcs)
                    ]
                    for axis in range(self.ndim)
                ],
                dtype=xp.int64,
            )
            for side in ("min", "max")
        )

    @staticmethod
    def _wrap_periodic(values: Array, lower: float, upper: float) -> Array:
        """Wrap ``values`` into ``[lower, upper)``.

        The domain holds ``lower <= x < upper``.  The modulo can round a
        value just below ``lower`` up to exactly ``upper``, which would then
        count as outside; such a value is the periodic image of ``lower``.
        """
        wrapped = lower + (values - lower) % (upper - lower)
        return xp.where(wrapped >= upper, lower, wrapped)

    def _device_bounds(self) -> tuple[Any, Any]:
        """Return the lower and upper bounds as arrays of the active backend.

        Rebuilt when the backend or the bounds change; no host-to-device copy per call.
        """
        key = (xp.get_backend(), tuple(self.lower_bound), tuple(self.upper_bound))
        cached = getattr(self, "_bounds_cache", None)
        if cached is None or cached[0] != key:
            arrays = (
                xp.asarray(self.lower_bound, dtype=float),
                xp.asarray(self.upper_bound, dtype=float),
            )
            cached = (key, arrays)
            self._bounds_cache = cached
        return cached[1]

    @method(
        equations={
            "sides": r"\text{below} \iff x < l, \qquad \text{above} \iff x > u \quad (x \ge u \text{ on a periodic upper side})",
            "reflect": r"x \leftarrow 2b - x, \qquad v \leftarrow -v",
            "periodic": r"x \leftarrow l + (x - l) \bmod (u - l), \qquad x = u \mapsto l",
            "kill": r"\text{alive} \leftarrow \text{alive} \land l \le x < u \quad \text{after every axis}",
        },
        assumptions=(
            r"per axis in order, on alive markers not flagged for reinjection; $b$ the side crossed",
            "kill (code 0), reflect (1), periodic (2), reinject (3): a reinjected marker gets a new position from the injection zone",
            "a marker on a non-periodic upper side is killed, not reflected; a reflection that still lands outside kills the marker",
        ),
    )
    @sp.profile("simgeometry.apply_bc_arrays", tags=_PROFILE_TAGS)
    def apply_bc_arrays(
        self,
        positions: Array,
        velocities: Array,
        alives: ConfigValue,
        particle_bcs: Any | None = None,
    ) -> Array:
        """Apply particle boundaries and return markers reinjected this push.

        ``positions`` is ``(ndim, N)`` and ``velocities`` ``(nvel, N)``. One
        pass of the ``apply_particle_boundaries`` kernel reflects, wraps or
        kills the markers in place; markers crossing a reinject side get a new
        position from the injection zone here.
        """
        particle_bcs = particle_bcs or self.bcs_particles
        assert positions.shape[0] == self.ndim, (
            f"Expected positions with shape ({self.ndim}, N), got {positions.shape}"
        )
        num_markers = positions.shape[1]
        if particle_bcs is None or num_markers == 0:
            return xp.zeros(num_markers, dtype=bool)

        lower_codes, upper_codes = self.particle_boundary_codes(particle_bcs)
        reinjected = xp.zeros(num_markers, dtype=bool)
        self.boundary_kernel(
            positions,
            velocities,
            alives,
            reinjected,
            *self._device_bounds(),
            lower_codes,
            upper_codes,
        )
        num_reinjected = int(xp.count_nonzero(reinjected))
        if num_reinjected > 0:
            if self.injection_zone is None:
                raise ValueError(
                    "markers crossed a reinject face, but the domain has no injection_zone"
                )
            positions[:, reinjected] = self.injection_zone.draw_random_positions(
                num_reinjected,
            )
        return reinjected
