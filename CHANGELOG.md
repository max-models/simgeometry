# Changelog

All notable changes to this project are documented in this file and maintained manually. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `kernels/polygon_hit.hpp`: the swept hit test of polygon objects for the C++ kernels of other packages, with the bounding
  boxes that leave out the polygons a step does not reach.
- `simgeometry.magnets`: `Magnet(shape, polarization)`, a uniformly magnetized `Cuboid`, `Cylinder`
  or `Tube` (also moved by `translated` or `rotated`), and `Magnets`, several of them, with
  `magnetic_field(points)` (Magpylib) and `vector_potential(points)` (closed forms, finite
  everywhere). They need the new extra `simgeometry[magnets]`.

### Changed

- `SimulationDomain(grid, objects=..., bcs_field=..., bcs_particles=..., injection_zone=...)`
  takes a built mpiarray `Grid` (`Grid.from_params` builds one from a declared grid such as
  plasma-params' `UniformGrid`) and its bounds, communicator, decomposition and periodic axes
  with it; it no longer builds a grid. A field axis that is periodic where the grid's is not,
  or the other way round, is a `ValueError` naming the axis.
- `SimulationDomain` takes `injection_zone` from its caller instead of hard-coding one (x in
  1 to 5 mm, y and z in 0 to 20 mm); a reinject particle face without one is a `ValueError`.
- Docs: the figures of the tutorials have one column of panels, to be read on a phone.

### Removed

- The Metal (Apple GPU) versions of the containment kernels and the `metal` extra.
- `Grid`, `BoundingBox` and `DomainDecomposition` (with `PositionDecomposition`,
  `calculate_proc_sizes` and the decomposition views) moved to mpiarray: import them from
  `mpiarray.grid`, `mpiarray.boundingbox` and `mpiarray.domain_decomposition`. `simgeometry`
  no longer exports `Grid`. `Grid.show` and `Grid.show_3d` are gone: draw a grid with
  plasma-plots' `plot_grid(grid)`.
- simgeometry draws nothing: the drawing moved to plasma-plots' `plasma_plots.geometry`.
  `simgeometry/visualization.py` and `simgeometry/plotting.py` are gone, with `show`,
  `show_3d` and `plot` of every shape, collection, Boolean shape and section,
  `SimulationDomain.plot`/`show`/`show_3d`, `Section.show_3d`, `CutEdges.show`/`show_3d` and
  `BracketedEdgeGeometry.show_3d`, and the `display=`, `save=` and `backend=` options and the
  Matplotlib 3D views with them. Use `plot_shape(shape, ...)` (2D shapes, collections,
  sections, domains; `z=...` slices a 3D shape), `plot_shape_3d(shape, ...)` (PyVista),
  `plot_section_3d(section)`, `plot_decomposition(decomposition, lower, upper, n)` and
  `plot_crossings(edges)`. The `plot` and `interactive` extras are gone: install
  `plasma-plots[pyvista]` next to simgeometry. The tutorials draw with
  `plasma_plots.geometry`.

### Added

- `simgeometry/kernels/mesh_first_hits` and `mesh_inside` have CUDA versions: one thread
  per segment and per point, the same walk and the same Möller–Trumbore arithmetic as the
  Pyccel ones (`triangle_hit.cuh`, also for other packages), so `TriangleMesh.contains_points`
  and `TriangleMesh.crossings` no longer copy CuPy arrays to the host and back. On an RTX PRO
  4000 laptop GPU against 20 CPU threads, 1e6 queries on a 3968-face sphere: the `mesh_inside`
  kernel is 1.2 times the Pyccel one, the `mesh_first_hits` kernel 0.6 (its cell walk diverges),
  but `contains_points` is 2.6 to 5.6 times and `crossings` 6.7 times faster end to end, the
  copies being the rest; `benchmarks/mesh_queries.py` prints the numbers.
- `DomainDecomposition.position_decomposition` returns the same object for the same grid, so
  the particle containers of several species can tell that they share a decomposition and
  migrate together in one exchange.
- `EmitterTip(base, apex, apex_radius, half_angle)`: the tip of an electrospray or field
  emitter, a sheet of a hyperboloid of revolution with radius of curvature `apex_radius` at
  the apex that approaches the cone of `half_angle`, cut off at `base`; `EmitterTip2D` is its
  slice through the axis and the `(x, r)` profile for axisymmetric codes. Both level sets are
  the exact signed distance (the nearest point on the hyperbola from a monotone equation for
  its Lagrange multiplier, Eberly), so a micrometre apex in front of a millimetre gap needs no
  fine outline; about 0.8 s for 1e6 points. `facing_plane` builds the tip whose centre plane is
  a given gap in front of the apex: the hyperboloid-plane geometry with an analytic vacuum
  field. Docs notebook "Emitter tip", with the extractor as a `Tube` and `Aperture2D.slit`.
- `simgeometry/kernels/polygon_hit_pyccel.py`: the polygon-object hit test for Pyccel kernels,
  `object_hit_time` and `polygon_bounds`, the Pyccel version of `polygon_hit.cuh` and
  `polygon_hits.py`. Pyccel kernels of any package import them (picnic's fused 2D push)
  and cunumpy's kernel cache builds them with the kernel (needs cunumpy with dependency
  builds, cunumpy#138). `absorb_polygons_2d` (Pyccel) uses them, with picnic's per-polygon
  bounding-box skip: the same results, 4.8 times faster with boxed objects and 8.7 times
  without (400 000 swept markers, 40 polygons in 10 objects, serial).

- `TriangleMesh(vertices, faces)`: a surface of triangles, closed (watertight and
  consistently oriented: an inside test, outward normals, volume) or open (wall panels with
  gaps: no inside, normals facing the segment). `TriangleMesh.read` loads STL (ASCII and
  binary, vertices merged), OBJ and NPZ, and other formats through `meshio` if installed, so a
  first wall from CAD can be used as it is. Queries are exact for the triangles and go through
  a uniform grid of cells (`simgeometry._triangle_grid`) and two compiled kernels with NumPy
  fallbacks: `mesh_first_hits` walks each segment through its cells (Amanatides–Woo) and tests
  their triangles (Möller–Trumbore, `simgeometry.kernels.triangle_hits`), `mesh_inside`
  compares a point with the nearest node of its cell, whose state is precomputed by counting
  crossings along the grid lines of all three axes. About 0.1–0.2 s for 1e5 segments against
  1e5 triangles and 0.1 s for 1e6 points on one core (Pyccel).
- `FourierSurface(r_cos, z_sin, n_field_periods, r_sin=, z_cos=)`: a closed toroidal surface in
  VMEC's and ConStellaration's `SurfaceRZFourier` layout (`from_boundary` reads a
  `boundary.json` dict, its JSON or a `SurfaceRZFourier`; `to_boundary` writes it), e.g. a
  stellarator's plasma boundary or first wall. Points, outward normals, volume and area
  (spectrally accurate), `closest` points by Newton steps, and membership and hits on its
  triangulation (`resolution` points per poloidal turn and field period,
  `triangulation_error`), with every hit moved onto the exact surface by Newton steps on
  `a + t d = X(theta, phi)` (`refine`; to 1e-10 m against the closed form of a circular torus).
  A segment that starts on the surface finds the next hit, so lines can be followed through it.
  `FourierSurface.offset(distance)` moves the surface along its normal and refits it with the
  fewest modes within a tolerance (default a hundredth of the distance; `offset_residual`).
- `crossings` handles both: exact for meshes, exact for Fourier surfaces where all hits were
  refined; `first_hit(starts, ends)` and `inside_at(points)` take point-major `(..., 3)`
  arrays and return `SurfaceHits` (hit, fraction, distance, point, normal, face, and the angles
  of a Fourier surface) and `(...)` masks, the layout of freeofcharge's wall queries.
- `simgeometry.data`: DESC's W7-X plasma boundary (standard configuration, `w7x_boundary`) and
  `w7x_like_wall(gap=0.10)`, a stand-in for W7-X's first wall that offsets the boundary by a
  uniform gap. It is not W7-X's wall, whose geometry is IPP's CAD.
- Docs: the example "Stellarator wall" (the stand-in wall, its gap, cross-sections and a fan of
  lines with their plasma entries and wall hits) and the object pages `TriangleMesh` and
  `FourierSurface`; method cards for both and the segment-triangle test, with a SymPy rule and
  the second-order convergence of a sphere's mesh volume and of the triangulated hits.

## [0.2.1] - 2026-11-07

### Fixed

- The cunumpy lower bound is 0.7.2, the first release with `KernelPackage`; 0.2.0 declared
  0.7.1 and did not import with it.

## [0.2.0] - 2026-11-07

### Added

- One example page per object of `simgeometry.objects`, from `Line` to `Helix`
  (`tutorials/objects/`, the Objects group of the Examples): how to build it, membership,
  level set and a figure.
- `Helix(start, radius, pitch, turns, wire_radius, axis=..., left_handed=...)`: a helical
  wire of round cross-section with hemispherical ends, e.g. the winding of an RF coil. Its
  level set is the distance from the centreline (Newton steps along it from the
  linearised minima of the nearest turns), exact within a wire radius of the wire and a
  bound farther away; `centreline(t)`, `wire_length`, volume and surface area.
- `PolarRepeat(source, count, axis=..., origin=...)`: ``count`` copies of a 3D shape about
  an axis, evaluated by folding the point's angle into the first sector, so its cost does
  not grow with ``count`` (the slits of a Faraday shield: ``tube - PolarRepeat(slit, 24)``;
  the cut cells of 24 slits as fast as of one).
- A Numerics section in the docs (header and sidebar): an overview of the geometry
  (`docs/src/content/docs/numerics/index.mdx`, with the main cards) and one page per module,
  from the shapes to the grids (starlight-theme's `methodcard: { pages: true }`).
- Method cards (methodcard) on the geometry: the inside tests and level sets of every shape
  (line, circle, sphere, boxes with fillets, polygons by the even-odd rule, triangles,
  apertures, the solids of revolution and the slanted tube), the Boolean, affine and section
  level sets, collections, outlines and boundary panels, the first crossings (analytic and
  sampled, Illinois), the swept polygon hit test and absorption, the edge crossings, cut edges
  and cut-cell fractions, the grid, the domain decomposition and the particle boundaries,
  with their assumptions and references. `test_method_cards.py` checks them: SymPy rules for
  19 closed forms, the observed order of `outlines`, `crossings` and
  `intersection_fractions`, and the cards of the docs against those of the code. Adds the
  `methodcard` dependency.
- `simgeometry.polygon_objects`: `polygon_objects(objects)` packs `Polygon` and
  `Aperture2D` objects into flat arrays, and `PolygonObjects.absorb(positions, alive,
  start=...)` absorbs the markers that end inside one or whose step crosses one of its
  edges, exactly, with the object each marker hit first. The kernel
  `simgeometry.kernels.absorb_polygons_2d` (Pyccel, NumPy, CUDA) and the shared hit test
  (`polygon_hit.cuh`, `polygon_hits.py`) moved here from picnic, so picnic and tree-d-3d use
  one implementation.
- `shape.yee_fractions(grid)` (`simgeometry.fractions.yee_fractions`): the cut-cell
  geometry of a Yee grid in 2D and 3D, for conformal (Dey–Mittra-type) field solvers: the
  fraction of every edge's length and every face's area inside the shape, the length of the
  surface's trace in every face and that length weighted by the sine between the surface
  and the face. Exact for planes; for curved surfaces second order (a circle's area and
  perimeter, a sphere's area from the traces). Edges use all crossings, so slits narrower
  than a cell are kept; walls on grid lines count like a staircase. Works for every shape
  `crossings` supports, sampled where it is not analytic.
- `SlantedTube(start, end, inner_radius, outer_radius, cut_normal)`: a tube (a rod with
  `inner_radius=0`) along any axis whose end at `end` is cut by the plane through `end`
  with the outward normal `cut_normal`, such as an oven nozzle cut at 45°. Membership,
  bounds, volume and surface area are exact; the level set is the larger of the distances
  to the uncut tube and to the cut plane (exact on the faces, a bound near the cut's rim);
  `crossings` are analytic (both walls, the flat end and the cut), so particles in a thin
  duct find every wall. Meshes, `show_3d`, node masks and conductors work as for the other
  solids. The tutorial "Shapes and node masks" shows one.

- `Rectangle(..., fillet=r)`: a rectangle with rounded corners, up to a stadium at half
  the shorter side; `Cuboid(..., fillet=r)` rounds the edges and corners of a box, like
  the `fillet` of the solids of revolution. Both keep the exact level set (the rounded
  box distance), analytic `crossings`, segment intersections, closest points and
  normals; the outline is straight edges and arcs, refined by `max_spacing`. The
  tutorial "Shapes and node masks" shows them.
- `show_3d(points=...)` overlays labelled point sets, e.g. samples, grid nodes or
  crossings: an array in the `(3, n)` layout (or `(n, 3)`), or a dict of label to array or
  to `{"points", "vectors", "color", "size"}`, with optional arrows such as normals. The
  PyVista backend draws them with plasma-plots' `pyvista_points` in the same legend as the
  objects (needs `plasma-plots>=0.2.5`); Matplotlib uses `scatter` and `quiver`. The
  tutorials "Shapes and node masks" and "Sampling, export and diagnostics" use it.
- `Section.outlines(max_spacing, resolution=, bounds=, world=)`: the sampled boundary loops of a
  plane section in plane coordinates (holes clockwise), or on the plane in 3D with
  `world=True`; `Section.show_3d()` draws the sliced shape, the cutting plane and the outline in
  3D (Matplotlib or PyVista). The tutorial "Slices and coordinate sampling" uses it.
- `DomainDecomposition.preview(size, decompose=..., periodic=..., rank=...)` (or
  `proc_sizes=`): the decomposition a `size`-rank run would use, without a communicator, for
  inspection and planning; `subdomain_boxes(...)` returns every rank's subdomain corners,
  `show_3d(...)` draws them as boxes coloured by rank (plasma-plots, optional `shape=`) and
  `show(...)` as rectangles in 2D. The tutorial "Parallel grids" shows an 8-rank scene.
- `bracketed_edge_geometry(...).points` and `.normals`: the crossings in world coordinates
  and the outward normals there, `(ndim, n)` like `cut_edges()`; `crossing_owners` indexes
  each crossing's object. `BracketedEdgeGeometry` now keeps `spacing`, `periodic` and
  `objects`, and `CutEdges` its `geometry`.
- `CutEdges.show_3d()` and `BracketedEdgeGeometry.show_3d()`: the translucent surface, the
  crossings and, optionally, the outward normals and solid nodes in 3D (PyVista or
  Matplotlib). The tutorials "Grid intersections and cut edges" and "Conductors and level
  sets" use them.
- The PyVista backend of `show_3d` draws the surfaces with plasma-plots' `pyvista_surfaces`
  (plasma-plots is now part of the `interactive` extra); `color_by="voltage"` colours a
  collection's conductors by their voltage at time `t`.
- `level_set_field()`: the level set on a grid in the layout of plasma-plots' 3D views, for
  `field.plasma.plot.isosurface(...)`; `evaluate(quantity="level_set")`.
- Interactive 3D scenes in the tutorials "Inspecting geometry" and "Conductors and level
  sets" (starlight-theme v0.5.0, `plasma_plots.scene`).
- More interactive 3D scenes in the tutorials: the new solids and a 3D node mask, 3D
  transforms and Booleans, an oblique slice through a shell, interior and surface samples,
  3D cut edges with normals, the level set of a slotted electrode and its grid-edge crossings.
- `DomainDecomposition.owner_ranks(positions, lower_bound, upper_bound, num_gridpoints,
  layout)` and `owned_mask(...)`: vectorised position-to-rank lookup for NumPy and CuPy arrays
  (`(ndim, n)` by default, `layout="particle_major"` for `(n, ndim)`).
- `DomainDecomposition.position_decomposition(lower_bound, upper_bound, num_gridpoints)`: the
  decomposition with the grid bound in, implementing the `PositionDecomposition` protocol
  (`comm`, `rank`, `size`, `owners(positions)`, `owned_mask(positions)`).
- `Shape2D.outlines(max_spacing=None)`: the closed boundary loops of a 2D shape as
  counter-clockwise `(2, n)` arrays, with edges refined to at most `max_spacing`, or graded
  by a spacing function of position; also on transformed 2D shapes. Plotting draws shapes
  from it.
- Tutorial "Boundary outlines": uniform and graded outlines, their convergence, and
  outlines of transformed shapes.
- `outlines()` on 2D Boolean shapes (union, intersection, difference, nested), through
  shapely (the `clip` extra): outer boundaries counter-clockwise, holes clockwise.
- `shape.crossings(start, end)`: the first boundary crossing of many segments at once
  (fraction, point and outward normal), so particles cannot step through thin objects;
  analytic for polygons, polylines, circles, spheres, boxes and their affine transforms,
  sampled for other shapes.
- `shape.boundary_panels(max_spacing)`: the outline as straight panels with midpoints,
  lengths, tangents and outward normals (`simgeometry.panels.Panels`).
- `Polyline`: an open curve of zero thickness (thin plates, wires), with an open outline,
  panels and crossings.
- `Aperture2D.slit(...)`: two rectangular plates. `exact_outline` and `closed` flags on 2D
  shapes.
- The tutorial covers holes, polylines, panels and crossings.
- scope-profiler regions for the expensive operations (`simgeometry.node_mask`,
  `simgeometry.crossings`, `simgeometry.to_mesh`, ...), off unless the application enables
  the `simgeometry` tag (`sp.setup(enable_tags=["simgeometry"])`). scope-profiler is now a
  runtime dependency.
- `shape.level_set(points)`: an analytic level set, negative inside and positive outside like
  `signed_distance`, with `has_level_set` and `level_set_exact` (the Euclidean signed
  distance). Exact for lines, circles, spheres, rectangles, cuboids, polygons, triangles,
  apertures and the new solids; Booleans combine level sets by min/max, transforms scale
  them by their smallest stretch (exact for rigid motions and uniform scaling), sections and
  collections pass them on. Function objects and `Aperture3D` have none.
- `Cylinder`, `Tube` (hollow cylinder), `Cone` (frustum, or cone with one radius 0) and
  `Torus`, along any axis, with exact level sets, volumes, surface areas and tight bounding
  boxes; `fillet=` rounds the edges of cylinders and tubes.
- Conductors on `GeometryCollection`: `voltages={name: value or function of t}`,
  `with_voltages(...)` (same geometry, other voltages), `voltages_at(t)`, `conductors`, and
  `dirichlet_values(grid or points, t=...)` with the label and voltage of each node
  (`DirichletValues`; NaN outside conductors).
- Tutorial "Conductors and level sets": an Einzel lens of three ring electrodes with voltages.
- `benchmarks/level_set_crossings.py`: edge crossings on level sets against bisection.

### Changed

- Requires cunumpy 0.7.2 or newer, for its `KernelPackage`.
- The kernels are built with cunumpy's `KernelPackage`
  (`simgeometry.kernels.KERNEL_PACKAGE`): `kernels/_build.py`, `kernels/_metal.py` and
  `kernels/compile.py` are gone, and the build cache is still `SIMGEOMETRY_KERNEL_CACHE`.
- `__version__` is read from the installed package metadata (`importlib.metadata`), not hardcoded,
  so it can no longer disagree with `pyproject.toml` (the 0.1.1 wheel reported 0.1.0).
- One out-of-range rule for owners: per axis, positions below the lower bound belong to the
  first block and positions at or above the upper edge to the last (the block index is clipped).
  `owner_rank_for_position` now calls `owner_ranks`; positions below the lower bound used to go
  to the last block.
- `Aperture2D(axis=...)` now sets the beam axis: `axis=1` builds the plates with the beam
  along y. Before, `axis` was ignored and the beam always ran along x, as it still does
  for `axis=0`.
- 2D shapes have no `get_vertices()` any more; use `outlines()`, which returns `(2, n)`
  arrays. `PointList` and `Point` are gone.
- `intersection_fractions` (and so `bracketed_edge_geometry`) refines crossings of shapes with
  a level set by linear interpolation and Illinois steps on it, about 8 evaluations per edge
  instead of 50 (2.5 to 3.3 times faster on NumPy, equally accurate); edges without a sign
  change of the level set are bisected as before. A level-set crossing is the root itself, not
  the end of the last bisection interval inside the object.
- The sampled paths of `cut_edges`/`intersect_segment` and `crossings` refine on the level set
  when there is one; `crossings` then takes its normal from the level-set gradient, as does
  `surface_normal`. `signed_distance` returns an exact level set directly, and `to_mesh`
  contours the level set of any shape that has one (it did so for balls and boxes only).
- The `FunctionObject3D` example is a rounded cube; use `Torus` for a torus.

### Removed

- Multipatch geometry: the `simgeometry.multipatch` module and the multipatch support in
  `simgeometry.grid` (`MultiPatchGridComposite`). The tutorial is now "Parallel grids".

### Fixed

- The docstrings render on the API pages: code spans instead of the reST roles (`:func:`,
  `:class:`, `:meth:`, ...).
- `Cuboid` keeps its bounds as host floats, so its `crossings` work on CuPy.
- `Polygon.contains_points` with the compiled kernels accepts vertices that are not
  C-ordered (a transposed `(2, n)` array).
- `Aperture2D` documents its `axis` as `0` or `1` and its vertices as `(axial, radial)`.
- `Polygon.contains_points` with the compiled kernels returns an empty mask for no points
  instead of raising (this also broke `intersect_segment` for segments missing a polygon).

## [0.1.0] - 2026-10-05

### Added

- Package layout with a console entry point and pytest tests.
- Astro + Starlight documentation site with executed tutorials and a generated API reference.
- GitHub Actions for tests, ruff, pyright, tutorials, documentation and PyPI publishing.
