---
title: Quickstart
description: Build a grid and query a shape with simgeometry.
---

Install `simgeometry`, then use its geometry modules from Python:

```python
from mpiarray.grid import Grid
from simgeometry.objects import Circle

grid = Grid(ndim=2, lower_bound=(0, 0), upper_bound=(1, 1), num_gridpoints=(32, 32))
circle = Circle(midpoint=(0.5, 0.5), radius=0.25)
mask = circle.node_mask(grid)
```

`mask` marks the grid nodes inside the circle.

Continue with [grids and coordinates](/simgeometry/examples/grids-and-coordinates/) to
understand node spacing and periodic axes, or [shapes and node
masks](/simgeometry/examples/shapes-and-node-masks/) for point queries and index lists.
For MPI layouts, see [parallel grids](/simgeometry/examples/parallel-grids/).


simgeometry draws nothing itself; draw objects and sections with
[plasma-plots](https://max-models.github.io/plasma-plots/guides/geometry/)
(`uv pip install "plasma-plots[pyvista]"`):

```python
from plasma_plots.geometry import plot_shape, plot_shape_3d
from simgeometry import Sphere

shell = Sphere((0, 0, 0), 1) - Sphere((0, 0, 0), 0.4)
plot_shape_3d(shell, opacity=0.6).show()
plot_shape(shell, z=0.2)
```

See [Geometry inspection and queries](/simgeometry/getting-started/geometry-api/)
for coordinate conventions, accuracy, return values, and optional dependencies.
