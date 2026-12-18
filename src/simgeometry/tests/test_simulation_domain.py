"""`SimulationDomain` on a built grid, and its injection zone."""

from __future__ import annotations

from types import SimpleNamespace

import cunumpy as xp
import numpy as np
import pytest
from mpiarray.boundingbox import BoundingBox
from mpiarray.grid import Grid

from simgeometry import SimulationDomain


class _Conditions:
    """Faces as ``get_bc(dir, side).bc_type`` gives them, like plasma-params' classes."""

    def __init__(self, **faces: tuple[str, str]) -> None:
        self.faces = faces

    def get_bc(self, dir: str, side: str) -> SimpleNamespace:
        lower, upper = self.faces[dir]
        return SimpleNamespace(bc_type=lower if side == "min" else upper)


def _grid(periodic=(False, True), **values) -> Grid:
    params = {
        "ndim": 2,
        "lower_bound": (0.0, 0.0),
        "upper_bound": (1.0, 2.0),
        "num_gridpoints": (11, 8),
        "periodic": periodic,
    }
    params.update(values)
    return Grid(**params)


def test_the_domain_takes_the_built_grid():
    walls = _Conditions(x=("dirichlet", "dirichlet"), y=("periodic", "periodic"))
    grid = _grid()
    domain = SimulationDomain(grid, bcs_field=walls)
    assert domain.grid is grid
    assert domain.ndim == 2 and domain.periodic == (False, True)
    assert domain.lower_bound == (0.0, 0.0) and domain.upper_bound == (1.0, 2.0)
    assert domain.bcs_field is walls
    assert domain.injection_zone is None


def test_the_domain_takes_the_grids_decomposition():
    grid = _grid(
        periodic=None,
        ndim=1,
        lower_bound=(0.0,),
        upper_bound=(1.0,),
        num_gridpoints=5,
        domain_decomposition=[True],
    )
    domain = SimulationDomain(grid)
    assert domain.domain_decomposition_class.decompose == [True]
    assert domain.proc_sizes == grid.proc_sizes


@pytest.mark.parametrize(
    ("periodic", "message"),
    [
        (
            (False, False),
            "axis y: the field boundaries are periodic but the grid is not",
        ),
        ((True, True), "axis x: the field boundaries are not periodic but the grid is"),
    ],
)
def test_the_field_boundaries_must_match_the_grids_periodic_axes(periodic, message):
    walls = _Conditions(x=("dirichlet", "dirichlet"), y=("periodic", "periodic"))
    with pytest.raises(ValueError, match=message):
        SimulationDomain(_grid(periodic=periodic), bcs_field=walls)


def test_reinjected_markers_reappear_in_the_injection_zone():
    zone = BoundingBox(lower_bound=(0.2, 0.5), upper_bound=(0.4, 1.5))
    markers = _Conditions(x=("reinject", "kill"), y=("periodic", "periodic"))
    domain = SimulationDomain(_grid(), bcs_particles=markers, injection_zone=zone)
    positions = xp.asarray(np.array([[-0.1, 0.5], [1.0, 1.0]]))
    velocities = xp.zeros((3, 2))
    alives = xp.ones(2, dtype=bool)
    reinjected = xp.to_numpy(domain.apply_bc_arrays(positions, velocities, alives))
    assert reinjected.tolist() == [True, False]
    x, y = xp.to_numpy(positions)[:, 0]
    assert 0.2 <= x <= 0.4 and 0.5 <= y <= 1.5


def test_a_reinject_face_needs_an_injection_zone():
    markers = _Conditions(x=("kill", "reinject"), y=("kill", "kill"))
    with pytest.raises(ValueError, match="needs an injection_zone"):
        SimulationDomain(_grid(), bcs_particles=markers)
    # conditions given at push time (per species) are checked when markers cross
    domain = SimulationDomain(
        _grid(), bcs_particles=_Conditions(x=("kill", "kill"), y=("kill", "kill"))
    )
    positions = xp.asarray(np.array([[1.5], [1.0]]))
    with pytest.raises(ValueError, match="no injection_zone"):
        domain.apply_bc_arrays(
            positions, xp.zeros((3, 1)), xp.ones(1, dtype=bool), particle_bcs=markers
        )
