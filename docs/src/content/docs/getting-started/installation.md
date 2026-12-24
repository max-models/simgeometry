---
title: Installation
description: Create a Python environment and install simgeometry.
---

Python 3.10 or newer is required. Add simgeometry to a [uv](https://docs.astral.sh/uv/)
project:

```bash
uv add simgeometry
```

or install it into an existing environment with `uv pip install simgeometry`.

Import the shapes with `from simgeometry import Circle`; the grid they are evaluated on comes
from mpiarray (`from mpiarray.grid import Grid`).

## Optional extras

| Extra  | Installs |
| ------ | -------- |
| `evaluate` | xarray for labelled coordinate samples |
| `magnets` | Magpylib and SciPy for the field of permanent magnets |
| `mesh` | scikit-image for contour and surface extraction |
| `clip` | shapely for the outlines of Boolean shapes |
| `mpi` | mpi4py for MPI runs |
| `pyccel` | Pyccel for the compiled CPU containment kernels |
| `gpu` | CuPy for the CUDA kernels |
| `test` | pytest, pytest-cov, and mpi4py |
| `docs` | the notebook runner, plasma-plots, Matplotlib, and griffe for the API reference |
| `dev` | development tools plus the `test` and `docs` extras |

simgeometry draws nothing. Its shapes, sections, grids and crossings are drawn by
[plasma-plots](https://max-models.github.io/plasma-plots/guides/geometry/)
(`plasma_plots.geometry`); install it next to simgeometry, with PyVista for the 3D scenes:

```bash
uv pip install "plasma-plots[pyvista]"
```

For development, in a clone of the repository:

```bash
uv sync --extra dev
```

Run the tests from the repository root with `uv run pytest src/simgeometry/tests`.
