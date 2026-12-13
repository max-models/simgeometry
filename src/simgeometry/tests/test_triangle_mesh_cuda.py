"""The CUDA versions of the mesh kernels: the device path against the host path.

The device runs the same arithmetic as the Pyccel versions (a segment walk and a
crossing count, Möller–Trumbore for every triangle), so the hits agree exactly
and the fractions to rounding. Skipped without CuPy.
"""

from __future__ import annotations

from contextlib import contextmanager

import cunumpy as xp
import numpy as np
import pytest

from simgeometry import TriangleMesh
from simgeometry.kernels.mesh_first_hits import kernel as first_hits
from simgeometry.kernels.mesh_inside import kernel as inside_kernel
from simgeometry.objects.triangle_mesh import uv_sphere

pytest.importorskip("cupy")
import cupy as cp  # noqa: E402

CUBE_VERTICES = np.array(
    [[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)]
)
CUBE_FACES = np.array(
    [
        [0, 1, 3], [0, 3, 2],  # x = 0
        [4, 6, 7], [4, 7, 5],  # x = 1
        [0, 4, 5], [0, 5, 1],  # y = 0
        [2, 3, 7], [2, 7, 6],  # y = 1
        [0, 2, 6], [0, 6, 4],  # z = 0
        [1, 5, 7], [1, 7, 3],  # z = 1
    ]
)  # fmt: skip


@contextmanager
def _backend(name):
    """Run the block on backend ``name``, restoring the previous one after."""
    previous = xp.get_backend()
    xp.set_backend(name)
    try:
        yield
    finally:
        xp.set_backend(previous)


@pytest.fixture
def device():
    """Run the test on the CuPy backend, restoring the previous one after."""
    with _backend("cupy"):
        yield


def _device_args(mesh, *arrays):
    """``arrays`` and the mesh and grid arrays of ``mesh``, all CuPy arrays."""
    grid = mesh.grid
    return [
        cp.asarray(array)
        for array in (
            *arrays,
            mesh.vertices,
            mesh.faces,
            grid.lower,
            grid.spacing,
            grid.cells,
            grid.cell_start,
            grid.cell_faces,
            grid.node_inside,
        )
    ]


def _hits(mesh, a, b, t_min):
    """Host and device fractions and faces of ``a -> b``, with the same arguments."""
    n = a.shape[1]
    grid = mesh.grid
    fraction = np.full(n, 2.0)
    face = np.full(n, -1, dtype=np.int64)
    first_hits(
        a,
        b,
        mesh.vertices,
        mesh.faces,
        grid.lower,
        grid.spacing,
        grid.cells,
        grid.cell_start,
        grid.cell_faces,
        t_min,
        fraction,
        face,
    )
    args = _device_args(mesh, a, b)
    dev_fraction = cp.full(n, 2.0)
    dev_face = cp.full(n, -1, cp.int64)
    first_hits(*args[:9], t_min, dev_fraction, dev_face)
    return (fraction, face), (cp.asnumpy(dev_fraction), cp.asnumpy(dev_face))


def _inside(mesh, points):
    """Host and device masks of ``points`` inside ``mesh``."""
    n = points.shape[1]
    grid = mesh.grid
    mask = np.zeros(n, dtype=bool)
    inside_kernel(
        points,
        mesh.vertices,
        mesh.faces,
        grid.lower,
        grid.spacing,
        grid.cells,
        grid.cell_start,
        grid.cell_faces,
        grid.node_inside,
        mask,
    )
    args = _device_args(mesh, points)
    dev_mask = cp.zeros(n, cp.bool_)
    inside_kernel(*args[:9], dev_mask)
    return mask, cp.asnumpy(dev_mask)


@pytest.mark.parametrize("closed", [True, False])
def test_first_hits_matches_the_host(closed):
    sphere = uv_sphere(1.0, 12, 24)
    mesh = TriangleMesh(sphere.vertices, sphere.faces, closed=closed)
    rng = np.random.default_rng(3)
    a = rng.uniform(-1.6, 1.6, (3, 4000))
    b = a + rng.uniform(-1.2, 1.2, (3, 4000))
    # segments that start outside the grid's box, or do not meet the mesh at all
    a[:, :200] += 10.0
    b[:, 200:400] = a[:, 200:400] + 0.01
    for t_min in (0.0, 1e-12):
        host, dev = _hits(mesh, a, b, t_min)
        assert np.array_equal(host[1], dev[1])
        assert np.allclose(host[0], dev[0], rtol=0, atol=1e-13)
        assert np.allclose(dev[0][dev[1] < 0], 2.0)
        assert np.all(dev[0][dev[1] >= 0] <= 1.0)


def test_first_hits_of_a_cube_are_exact():
    cube = TriangleMesh(CUBE_VERTICES, CUBE_FACES)
    rng = np.random.default_rng(4)
    start = rng.uniform(0.1, 0.9, (3, 500))
    end = start + np.array([[3.0], [0.1], [-0.05]])
    (fraction, face), (dev_fraction, dev_face) = _hits(cube, start, end, 1e-12)
    assert np.array_equal(face, dev_face) and np.all(dev_face >= 0)
    assert np.allclose(dev_fraction, (1.0 - start[0]) / 3.0, atol=1e-14)


def test_inside_matches_the_host():
    mesh = uv_sphere(1.0, 12, 24)
    rng = np.random.default_rng(5)
    points = rng.uniform(-2.0, 2.0, (3, 20_000))
    points[:, :100] = 5.0  # outside the grid's box
    mask, dev_mask = _inside(mesh, points)
    assert np.array_equal(mask, dev_mask)
    # points on the coordinate planes, and points exactly on the surface: a point
    # on a triangle is found by the arithmetic of the version that tests it, which
    # differs in the last bit, so only points off the surface are compared
    special = np.concatenate(
        [
            np.zeros((3, 500)),
            rng.uniform(-1.0, 1.0, (3, 500)),
            mesh.vertices.T[:, :500],
        ],
        axis=1,
    )
    off_surface = np.abs(np.linalg.norm(special, axis=0) - 1.0) > 1e-9
    mask, dev_mask = _inside(mesh, special)
    assert np.array_equal(mask[off_surface], dev_mask[off_surface])


def test_inside_of_an_open_mesh_is_false(device):
    square = TriangleMesh(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        [[0, 1, 2], [0, 2, 3]],
    )
    assert not np.any(square.contains_points(cp.asarray(np.full((3, 50), 0.5))))
    inverted = TriangleMesh(square.vertices, square.faces, inverted=True)
    assert np.all(inverted.contains_points(cp.asarray(np.full((3, 50), 0.5))))


def test_empty_queries_launch_nothing(device):
    mesh = uv_sphere(1.0, 8, 16)
    empty = cp.zeros((3, 0))
    assert mesh.contains_points(empty).shape == (0,)
    hits = mesh.crossings(empty, empty)
    assert hits.hit.shape == (0,) and hits.fraction.shape == (0,)


def test_contains_points_and_crossings_run_on_the_device(device):
    mesh = uv_sphere(1.0, 12, 24)
    rng = np.random.default_rng(6)
    points = rng.uniform(-1.5, 1.5, (3, 3000))
    a = rng.uniform(-1.5, 1.5, (3, 3000))
    b = a + rng.uniform(-1.0, 1.0, (3, 3000))

    with _backend("numpy"):
        host_inside = mesh.contains_points(points)
        host_hits = mesh.crossings(a, b)
    inside = mesh.contains_points(cp.asarray(points))
    hits = mesh.crossings(cp.asarray(a), cp.asarray(b))

    assert isinstance(inside, cp.ndarray) and isinstance(hits.hit, cp.ndarray)
    assert np.array_equal(cp.asnumpy(inside), host_inside)
    assert np.array_equal(cp.asnumpy(hits.hit), np.asarray(host_hits.hit))
    assert np.allclose(
        cp.asnumpy(hits.fraction),
        np.asarray(host_hits.fraction),
        rtol=0,
        atol=1e-13,
        equal_nan=True,
    )
    assert np.allclose(
        cp.asnumpy(hits.normal),
        np.asarray(host_hits.normal),
        rtol=0,
        atol=1e-12,
        equal_nan=True,
    )
