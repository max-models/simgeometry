"""`SimulationDomain` built from a declared grid, and its injection zone."""

from __future__ import annotations

from types import SimpleNamespace

import cunumpy as xp
import numpy as np
import pytest
from mpiarray.boundingbox import BoundingBox

from simgeometry import SimulationDomain


class _Conditions:
    """Faces as ``get_bc(dir, side).bc_type`` gives them, like plasma-params' classes."""

    def __init__(self, **faces: tuple[str, str]) -> None:
        self.faces = faces

    def get_bc(self, dir: str, side: str) -> SimpleNamespace:
        lower, upper = self.faces[dir]
        return SimpleNamespace(bc_type=lower if side == "min" else upper)


def _grid(**values):
    params = {
        "ndim": 2,
        "lower_bound": (0.0, 0.0),
        "upper_bound": (1.0, 2.0),
        "num_gridpoints": (11, 8),
    }
    params.update(values)
    return SimpleNamespace(**params)


def test_from_params_builds_the_declared_grid_periodic_by_the_field_walls():
    walls = _Conditions(x=("dirichlet", "dirichlet"), y=("periodic", "periodic"))
    domain = SimulationDomain.from_params(_grid(), bcs_field=walls)
    assert domain.ndim == 2 and domain.grid.num_gridpoints == (11, 8)
    assert domain.grid.periodic == (False, True)
    # anisotropic: L/(n-1) on the bounded axis, L/n on the periodic one
    np.testing.assert_allclose(domain.grid.grid_spacing, (0.1, 0.25))
    assert domain.bcs_field is walls
    assert domain.injection_zone is None
    bounded = SimulationDomain.from_params(_grid())
    np.testing.assert_allclose(bounded.grid.grid_spacing, (0.1, 2.0 / 7))


def test_from_params_takes_the_grids_decomposition():
    domain = SimulationDomain.from_params(
        _grid(
            ndim=1,
            lower_bound=(0.0,),
            upper_bound=(1.0,),
            num_gridpoints=5,
            domain_decomposition=[True],
        )
    )
    np.testing.assert_allclose(domain.grid.grid_spacing, (0.25,))


def test_reinjected_markers_reappear_in_the_injection_zone():
    zone = BoundingBox(lower_bound=(0.2, 0.5), upper_bound=(0.4, 1.5))
    markers = _Conditions(x=("reinject", "kill"), y=("periodic", "periodic"))
    domain = SimulationDomain.from_params(
        _grid(), bcs_particles=markers, injection_zone=zone
    )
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
        SimulationDomain.from_params(_grid(), bcs_particles=markers)
    # conditions given at push time (per species) are checked when markers cross
    domain = SimulationDomain.from_params(
        _grid(), bcs_particles=_Conditions(x=("kill", "kill"), y=("kill", "kill"))
    )
    positions = xp.asarray(np.array([[1.5], [1.0]]))
    with pytest.raises(ValueError, match="no injection_zone"):
        domain.apply_bc_arrays(
            positions, xp.zeros((3, 1)), xp.ones(1, dtype=bool), particle_bcs=markers
        )
