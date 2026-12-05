# CODEMAP: simgeometry

simgeometry is the geometry layer of the max-models codes: shapes with an inside test, a level
set and a normal, the first crossing of particle steps with them, cut-edge and cut-cell data on
a grid, uniform grids, and the MPI process grid that splits a domain over ranks. It builds on
cunumpy (NumPy/CuPy arrays and the `KernelPackage` that compiles its kernels), maybempi and
mpiarray (MPI and the field array layout), methodcard (method cards) and scope-profiler. It is
used by picnic (grids, domains, shapes, crossings, the containment and polygon-absorption
kernels), mpifield, mpiparticles, tree-d-3d, carafe (the `wellbalanced` checkout), beamtracer,
byob, freeofcharge and plasma-plots (`plasma_plots.geometry` draws its domains). It must never
import picnic (`tests/test_package_boundary.py` checks this).

## Layout

All paths are under `src/simgeometry/` unless they start at the repo root.

```
__init__.py              public exports: Grid, SimulationDomain, GeometryCollection, PolarRepeat, the objects
api.py                   GeometryAPI: mixin of every shape; thin methods that import the module doing the work
shapes.py                Shape (abstract), Shape1D, Shape2D (outlines, panels, plot), Shape3D (volume, area)
objects/                 the concrete shapes, one module each (see Main objects)
objects/axisymmetric.py  common frame of Cylinder, Tube, Cone, Torus, EmitterTip (any axis)
operations.py            BooleanShape, TransformedShape, PolarRepeat, Section (slices), rotation(), mask()
collection.py            GeometryCollection: named objects, overlap precedence, styles, conductor voltages
crossings.py             crossings(): first boundary crossing of many segments (particle steps)
queries.py               intersect_segment, closest_point, signed_distance, surface_normal, intersection_fractions
cut_edges.py             cut_edges(), diagnose(), bracketed_edge_geometry(): grid-edge intersections
fractions.py             cell_fractions(), yee_fractions(): solid fractions of cells, Yee edges and faces
panels.py                boundary_panels(): straight edges of a 2D outline for boundary-element solvers
polygon_objects.py       polygon_objects(): packs Polygon/Aperture2D objects for the absorb_polygons_2d kernel
_level_set.py            exact signed-distance formulas, Illinois root finding, level-set gradient
_rounded_box.py          line intervals, normals, closest points of filleted boxes
_triangle_grid.py        uniform cell grid over a triangle mesh (faces per cell, inside state of nodes)
boundingbox.py           BoundingBox: bounds, comm, periodic flags, random positions; owns a DomainDecomposition
grid.py                  Grid(BoundingBox): uniform nodes, spacing, local index ranges, node_points()
simulation_domain.py     SimulationDomain(BoundingBox): bounds + Grid + objects + field/particle boundaries
_particle_boundaries.py  default apply_particle_boundaries (pure cunumpy) used by SimulationDomain
domain_decomposition.py  DomainDecomposition: process grid, node cuts, owner ranks, mpiarray layout
_decomposition_views.py  drawing of the subdomains (DomainDecomposition.show / show_3d)
cylindrical.py           axisymmetric (x, r) grids: node_volumes, ring_volume, radial_weight_factors
evaluation.py            labelled sampling on axes (xarray), level_set_field
sampling.py              sample_interior, sample_surface
mesh.py                  SurfaceMesh, to_mesh (scikit-image marching cubes / contours), export
plotting.py              Matplotlib draw_shape, draw_domain (Shape2D.plot, SimulationDomain.plot)
visualization.py         show() and show_3d() (Matplotlib or PyVista via plasma-plots), section views
kernels/                 compiled kernels, one folder per kernel (see How it fits together)
data/                    W7-X plasma boundary (DESC) as JSON; w7x_boundary(), w7x_like_wall()
_bounds.py, _normalize.py, _types.py, _profiling.py, utils.py   small helpers, type aliases, profiling tag
tests/                   pytest suite, one file per object or feature
tutorials/               (repo root) notebooks, executed into the docs; tutorials/objects/ one per shape
docs/                    (repo root) Astro/Starlight site; numerics/ renders the method cards
benchmarks/level_set_crossings.py   (repo root) level-set crossings against bisection
```

## Main objects

| Name | File | What it is; key methods |
| --- | --- | --- |
| `Shape` | `shapes.py` | Base of every shape. `contains(coords)` (abstract), `contains_points(points)` (vectorised, default loops over `contains`), `level_set(points)` (via `_level_set`, sign flipped if `inverted`), `node_mask(grid)`, `get_indices_in_object(grid)`, `bounding_box`. Flags `has_level_set`, `level_set_exact`, `inverted`. |
| `Shape2D` / `Shape3D` | `shapes.py` | `outlines(max_spacing)`, `boundary_panels`, `plot`; flags `exact_outline`, `closed`. `volume`, `surface_area` in 3D. |
| `GeometryAPI` | `api.py` | Mixin of `Shape`: `evaluate`, `slice`, `show`, `show_3d`, `translated`/`rotated`/`scaled`/`transformed`, `union`/`intersection`/`difference` and the operators `\|`, `&`, `-`, `crossings`, `intersect_segment`, `closest_point`, `signed_distance`, `surface_normal`, `to_mesh`, `export`, `sample_interior`/`sample_surface`, `cut_edges`, `diagnose`, `cell_fractions`, `yee_fractions`. |
| 1D/2D objects | `objects/line.py`, `circle.py`, `rectangle.py`, `polygon.py`, `triangle.py`, `polyline.py`, `aperture2d.py`, `emitter_tip.py` | `Line`, `Circle`, `Rectangle` (optional `fillet`), `Polygon`, `Triangle`, `Polyline` (open curve, `closed = False`), `Aperture2D` (two plates; `Aperture2D.slit`), `EmitterTip2D`. |
| 3D objects | `objects/sphere.py`, `cuboid.py`, `cylinder.py`, `tube.py`, `cone.py`, `torus.py`, `slanted_tube.py`, `helix.py`, `aperture3d.py`, `emitter_tip.py` | `Sphere`, `Cuboid` (optional `fillet`), `Cylinder`, `Tube`, `Cone`, `Torus` (all `AxisymmetricShape`, any axis), `SlantedTube`, `Helix` (wire along a helix), `Aperture3D`, `EmitterTip` (hyperboloidal apex, `facing_plane`). |
| `FunctionObject2D/3D` | `objects/function_object.py` | Shape from a Python predicate `func(coords) -> bool` and a given bounding box; no level set. |
| `TriangleMesh`, `SurfaceHits` | `objects/triangle_mesh.py` | Closed or open triangle surface (CAD wall). `read` (STL, OBJ, NPZ, meshio), `save`, `inside_at`, `first_hit` (point-major), `contains_points`. Uses `_triangle_grid.py` and the `mesh_inside`, `mesh_first_hits` kernels. |
| `FourierSurface` | `objects/fourier_surface.py` | Toroidal surface in VMEC/ConStellaration `SurfaceRZFourier` layout. `from_boundary`/`to_boundary`, `point`, `normal`, `closest`, `offset`, `mesh` (its `TriangleMesh`), `first_hit` refined by Newton onto the exact surface. |
| `BooleanShape`, `TransformedShape`, `PolarRepeat`, `Section` | `operations.py` | Union/intersection/difference (deep copies of the operands), affine image, `count` rotated copies evaluated as one, plane section of a 3D/2D shape (`to_world`, `to_local`). |
| `GeometryCollection`, `DirichletValues` | `collection.py` | Named objects; label 0 is background, the last listed object wins overlaps. `labels`, `with_voltages`, `voltages_at(t)`, `dirichlet_values(grid_or_points, t)`, `conductors`, `collection["name"]`. |
| `crossings`, `Crossings` | `crossings.py` | First crossing of segments `start -> end`: `hit`, `fraction`, `point`, `normal`, `exact`, `surface`; `per_surface(weights)` for collections. |
| `CutEdges`, `BracketedEdgeGeometry` | `cut_edges.py` | All hits on grid edges (diagnostic) and the batched path used by solvers for edges whose end nodes differ. |
| `CellFractions`, `YeeFractions` | `fractions.py` | Sampled cell/face fractions; Yee edge and face fractions with surface traces. |
| `Panels` | `panels.py` | Midpoints, lengths, tangents, normals of outline edges. |
| `PolygonObjects` | `polygon_objects.py` | Packed polygons; `absorb(positions, alive, start=...)` runs `absorb_polygons_2d`. |
| `BoundingBox` | `boundingbox.py` | Bounds, `contains`, `draw_random_positions`, `comm`, `periodic`, `proc_sizes`; class attribute `random` (replaceable RNG). |
| `Grid` | `grid.py` | `num_gridpoints`, `grid_spacing`, `get_grid_points`, `meshgrid`, `node_points` (component-major), `get_cell_indices`, `num_gridpoints_local`, `proc_index_bounds`, `neighbor_ranks`. |
| `SimulationDomain` | `simulation_domain.py` | A `BoundingBox` with `grid`, `objects`, `bcs_field`, `bcs_particles`, `injection_zone`; `apply_bc_arrays`, `particle_boundary_codes`, `geometry` (objects as a collection), `cut_edges`, `cell_fractions`, `plot`. |
| `DomainDecomposition` | `domain_decomposition.py` | `proc_sizes`, `proc_coord`, `neighbour_ranks`, `node_cuts`, `get_index_bounds`, `subdomain_edges`, `subdomain_bounds`, `subdomain_boxes`, `owner_ranks`, `owned_mask`, `layout` (an `mpiarray.Layout`), `preview(size)`, `show`/`show_3d`. Module function `calculate_proc_sizes`. |
| `w7x_boundary`, `w7x_like_wall` | `data/__init__.py` | DESC's W7-X boundary as a `FourierSurface`, and a uniform offset of it (a stand-in, not W7-X's wall). |

## How it fits together

- Building geometry. A code creates objects from `simgeometry.objects` (or the top-level
  exports), combines them with operators (`a - b`, `a | b`, `a & b`, all in `api.py`, built in
  `operations.py`), transforms them (`translated`, `rotated`, `PolarRepeat`) and names them in a
  `GeometryCollection` (optionally with voltages). Booleans and transforms deep-copy their
  operands; a `GeometryCollection` keeps references.
- Domain and grid. `SimulationDomain(ndim, lower, upper, num_gridpoints, objects, bcs_field,
  bcs_particles, comm, domain_decomposition)` derives the periodic axes from
  `bcs_field.get_bc(dir="x", side="min").bc_type == "periodic"`, then builds itself as a
  `BoundingBox` (which creates a `DomainDecomposition`) and a `Grid` with the same flags. The
  boundary objects come from the application (picnic's config); simgeometry only reads
  `get_bc(dir=..., side=...).bc_type`.
- Membership. `Shape.node_mask(grid)` calls `contains_points(grid.node_points())` once and
  reshapes to the grid. Each object overrides `contains_points` with array code on the active
  cunumpy backend; `Polygon` calls the `contains_polygon_2d` kernel.
- Level sets. Analytic shapes implement `_level_set` with the formulas in `_level_set.py`;
  `Shape.level_set` adds the inversion. `BooleanShape` takes min/max of its operands,
  `TransformedShape` scales by the smallest singular value, `GeometryCollection` takes the min.
- Crossings. `crossings(shape, start, end)` (`crossings.py`) dispatches in `_first`:
  transforms are mapped back to the source; circles/spheres, boxes (also filleted), polygons
  and apertures, `SlantedTube`, `TriangleMesh` and `FourierSurface` are exact; everything else
  is sampled at `samples` points per step, then refined by Illinois steps on the level set
  (`_level_set.illinois_roots`) or by bisection of `contains_points`. Collections test each
  object and keep the earliest.
- Cut cells. `cut_edges.py` and `queries.intersection_fractions` find where grid edges cross
  surfaces (periodic seams wrapped); `fractions.py` computes cell, face and Yee fractions on top
  of `crossings`. Stencil coefficients stay in the solver codes (picnic).
- Particle boundaries. `SimulationDomain.apply_bc_arrays(positions, velocities, alives)`
  converts the boundary types to codes (`PARTICLE_BOUNDARY_CODES`: kill 0, reflect 1, periodic
  2, reinject 3) and calls `SimulationDomain.boundary_kernel`, by default
  `_particle_boundaries.apply_particle_boundaries` (cunumpy array code, not compiled). picnic
  replaces it with its compiled kernel of the same eight-array signature. Reinjected markers get
  positions from `injection_zone.draw_random_positions`.
- Absorption by 2D objects. `polygon_objects(objects)` packs `Polygon`s and `Aperture2D`s;
  `PolygonObjects.absorb` runs `kernels/absorb_polygons_2d` (exact swept test, first object
  wins).
- Compiled kernels. `kernels/__init__.py` defines `KERNEL_PACKAGE =
  cunumpy.kernels.KernelPackage("simgeometry")`. Each folder `kernels/<name>/` holds
  `<name>_pyccel.py` (CPU, compiled on first call, OpenMP), `<name>_numpy.py` (fallback),
  usually `<name>_cuda.cu` (CuPy arrays) and for the containment kernels `<name>_metal.py`
  (Apple GPU, float32); its `__init__.py` does `kernel = KERNEL_PACKAGE.from_folder(__name__)`,
  and `kernel(...)` picks the version from the array type. Kernels: `contains_box`,
  `contains_ball`, `contains_polygon_2d`, `absorb_polygons_2d`, `mesh_first_hits`,
  `mesh_inside` (the last two have no CUDA or Metal version). Shared device code:
  `polygon_hit.cuh` (CUDA), `polygon_hit_pyccel.py` (Pyccel, imported by picnic's fused 2D
  push), `polygon_hits.py` and `triangle_hits.py` (NumPy).
- MPI. `DomainDecomposition` picks `proc_sizes` (`calculate_proc_sizes`), splits nodes with
  `mpiarray.chunk_bounds` (`node_cuts`), so `Grid` index ranges, `layout()` for
  `mpiarray.DistributedArray` fields and the particle owners (`owner_ranks`, `owned_mask`) all
  follow one split. Without `mpi4py` maybempi provides a serial stand-in; `preview(size)` builds
  the split of a `size`-rank run with no communicator.
- GPU. Array code uses `cunumpy as xp`, so masks, level sets, crossings and particle
  boundaries run on CuPy when the cunumpy backend is CuPy. Inspection, meshing, `queries.py`,
  `cut_edges.py` and evaluation return NumPy host arrays.
- Profiling. Regions are named `simgeometry.<operation>` with tag `simgeometry`, registered
  opt-in in `__init__.py` (off unless the application enables the tag).

## Where to look for ...

- Add a new shape: a module in `objects/` subclassing `Shape2D`/`Shape3D` (or
  `CappedAxisymmetricShape` in `objects/axisymmetric.py`), export it in `objects/__init__.py`
  and `__init__.py`, add `tests/test_<name>.py` and `tutorials/objects/<name>.ipynb`.
- Change an exact signed distance: the shape's `_level_set` and the formulas in `_level_set.py`
  (rounded boxes: `_rounded_box.py`).
- Make a shape's crossing analytic: `crossings._first` dispatch plus a helper like `_ball`,
  `_box`, `_polygon`, or a `_first_crossing` method on the object (`SlantedTube`,
  `TriangleMesh`, `FourierSurface`).
- Change crossing conventions (start tolerance, normals): `crossings.py` (`START_TOLERANCE`,
  `_flip`, module docstring).
- Boolean, transform, polar repeat or slice behaviour: `operations.py`.
- Conductor voltages and Dirichlet values: `collection.py` (`with_voltages`,
  `dirichlet_values`, `DirichletValues`).
- Cut edges or embedded-boundary data for a solver: `cut_edges.py`
  (`bracketed_edge_geometry`), `queries.intersection_fractions`, `fractions.yee_fractions`.
- Closest points, signed distances, normals: `queries.py`.
- Particle boundary conditions (kill/reflect/periodic/reinject): `simulation_domain.py`
  (`apply_bc_arrays`) and `_particle_boundaries.py`.
- Injection zone of reinjected markers: `SimulationDomain.__init__` (`injection_zone`).
- Grid node positions, spacing, periodic node layout: `grid.py`.
- Which rank owns which nodes or particles, halo layouts: `domain_decomposition.py`.
- Axisymmetric (x, r) volumes and marker weights: `cylindrical.py`.
- A compiled containment or absorption kernel: `kernels/<name>/`; the build options in
  `kernels/__init__.py` and in cunumpy's `KernelPackage`.
- Triangle mesh queries and STL/OBJ reading: `objects/triangle_mesh.py`, `_triangle_grid.py`,
  `kernels/mesh_first_hits/`, `kernels/mesh_inside/`.
- Stellarator surfaces and the W7-X data: `objects/fourier_surface.py`, `data/`.
- Outlines and boundary-element panels: `Shape2D.outlines` in `shapes.py`, `panels.py`.
- Plots: `plotting.py` (Matplotlib drawings), `visualization.py` (`show`, `show_3d`, PyVista),
  `_decomposition_views.py` (rank subdomains).
- Labelled evaluation, sampling, mesh export: `evaluation.py`, `sampling.py`, `mesh.py`.
- Method cards (equations declared on the code): the `@method(...)` decorators throughout;
  checked by `tests/test_method_cards.py`, rendered in `docs/src/content/docs/numerics/`.

## Tests, examples and docs

- Tests: `src/simgeometry/tests/`, pytest, one file per object (`test_circle.py`,
  `test_triangle_mesh.py`, ...) and per feature (`test_crossings.py`, `test_cut_edges_3d.py`,
  `test_yee_fractions.py`, `test_domain_decomposition.py`, `test_level_sets.py`,
  `test_polygon_absorption.py`, `test_containment_kernels.py`, ...).
  `test_level_sets_fake_cupy.py` runs the level sets through a CuPy stand-in;
  `test_grid_mpi.py` needs exactly 4 MPI ranks (skipped otherwise); `test_method_cards.py`
  runs methodcard's suite (SymPy rules and convergence orders). Run `uv run pytest --cov .`
  (`make test`); CI (`.github/workflows/test_pytest.yml`) runs Python 3.10 to 3.13 with the
  `test` and `plot` extras.
- Examples: `tutorials/*.ipynb` (topics: grids, masks, parallel grids, inspection, slices,
  composite shapes, cut edges, sampling, outlines, conductors, stellarator wall) and
  `tutorials/objects/*.ipynb` (one per shape). `make docs-notebooks` executes and converts
  them into `docs/src/content/docs/examples/` (generated, not committed).
- Docs: `docs/` (Astro + Starlight, shared theme): `getting-started/`, `numerics/` (method
  cards), `development/`. `docs/hero.py` draws the home figure.
- Benchmark: `benchmarks/level_set_crossings.py`.
- `CHANGELOG.md` is kept by hand; `README.md` is rendered from `README.qmd` (`make readme`).

## Conventions and gotchas

- Array layout: points are component-major, `(ndim, n)`, almost everywhere (`contains_points`,
  `level_set`, `crossings`, `node_points`, particle arrays). The exceptions are
  `TriangleMesh`/`FourierSurface` `first_hit` and `inside_at`, which take point-major
  `(..., 3)` arrays, and `DomainDecomposition.owner_ranks(..., layout="particle_major")`.
- Level set sign: negative inside, positive outside, flipped for `inverted` shapes. Exact
  Euclidean distance only where `level_set_exact`; Booleans, collections, sections and
  non-similarity transforms give a bound on the distance.
- An inverted shape covers everything outside its geometry, but its bounding box is still that
  of the geometry: do not use the box to skip points.
- Grid nodes: on a bounded axis the first and last node sit on the bounds (spacing
  `L/(N-1)`); on a periodic axis the last node is one spacing before the upper bound (spacing
  `L/N`). Periodic axes come from the field boundary objects.
- Domain is half-open: `lower <= x < upper` for particles; a marker exactly on a non-periodic
  upper side is killed, and a reflection that still lands outside kills the marker.
- `SimulationDomain` hard-codes the `injection_zone` (x in 1 to 5 mm, y and z in 0 to 20 mm)
  in its constructor; applications that reinject must set it themselves.
- The objects take a `bc` argument stored as `_bc`; simgeometry never reads it. picnic sets and
  reads `_bc` (the potential) and `_bc_type`, and `TransformedShape`/`PolarRepeat` copy them
  from their source.
- Units are whatever the caller uses (SI in practice: the W7-X data is in metres).
- Kernels: Pyccel versions compile on first host call into `SIMGEOMETRY_KERNEL_CACHE`
  (default `~/.cache/simgeometry/kernels`); `SIMGEOMETRY_OPENMP=0` builds serial. Without
  Pyccel the NumPy versions run. Compiled kernels reject empty arrays (callers check first).
  Metal versions compute in float32 (relative error about 1e-5).
- `contains_box` and `contains_ball` kernels are not called by simgeometry's own shapes
  (`Rectangle`, `Cuboid`, `Circle`, `Sphere` use array code); picnic's kernel catalogue uses
  them. Only `Polygon` (`contains_polygon_2d`), `PolygonObjects` and `TriangleMesh` call kernels.
- `FunctionObject2D/3D` have no vectorised `contains_points`: the default in `Shape` loops in
  Python over the points, so masks on large grids are slow.
- `DomainDecomposition` without decomposed axes is "replicated": every rank holds the whole
  domain and owns every position. `calculate_proc_sizes` is not balanced (6 ranks in 3D give
  `(2, 1, 3)`).
- Optional dependencies are imported inside the functions that need them: xarray
  (`evaluate`), scikit-image (`to_mesh`), shapely (Boolean outlines), Matplotlib, PyVista and
  plasma-plots (`show_3d`), mpi4py.
- devel tests against the devel branches of the max-models packages (`[tool.uv.sources]` in
  `pyproject.toml`); PRs to main use PyPI only (`UV_NO_SOURCES`).
