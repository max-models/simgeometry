# simgeometry.objects

Concrete geometric objects that can be embedded in a simulation domain.

## Modules

- `__init__.py` - Package exports for geometric object definitions.
- `aperture2d.py` - Two-dimensional aperture helpers for geometric object definitions.
- `aperture3d.py` - Three-dimensional aperture helpers for geometric object definitions.
- `circle.py` - Circle helpers for geometric object definitions.
- `cuboid.py` - Cuboids, optionally with rounded edges.
- `emitter_tip.py` - Emitter tips: cones with a hyperboloidal apex, in 3D and as a planar slice.
- `fourier_surface.py` - Toroidal surfaces as Fourier series (a stellarator's boundary or wall), with normal offsets.
- `line.py` - Line helpers for geometric object definitions.
- `polygon.py` - Polygon helpers for geometric object definitions.
- `polyline.py` - Open polylines: curves of zero thickness (thin plates, wires).
- `rectangle.py` - Rectangles, optionally with rounded corners (stadiums).
- `slanted_tube.py` - Tubes and rods whose far end is cut by a slanted plane.
- `sphere.py` - Sphere helpers for geometric object definitions.
- `triangle.py` - Triangle helpers for geometric object definitions.
- `triangle_mesh.py` - Closed or open surfaces of triangles (a first wall from CAD), with exact inside tests and first hits.
