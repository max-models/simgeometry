"""The records of simple solids contain the points their shapes contain."""

import numpy as np
import pytest

from simgeometry import (
    Cone,
    Cuboid,
    Cylinder,
    Sphere,
    Torus,
    Tube,
)
from simgeometry.solid_records import (
    RECORD_COLUMNS,
    containing_record,
    scale_records,
    solid_records,
)

START, END = (0.1, -0.3, 0.2), (0.9, 0.5, 0.7)

SHAPES = {
    "cuboid": Cuboid((0.1, 0.2, -0.1), (1.0, 0.6, 1.4)),
    "sphere": Sphere((0.2, -0.1, 0.1), 0.7),
    "cylinder": Cylinder(START, END, 0.5),
    "cylinder-x": Cylinder((-0.5, 0.1, 0.0), (0.6, 0.1, 0.0), 0.5),
    "tube": Tube(START, END, 0.3, 0.8),
    "cone": Cone(START, END, 0.8, 0.0),
    "frustum": Cone(START, END, 0.2, 0.9),
    "inverted cuboid": Cuboid((0.1, 0.2, -0.1), (1.0, 0.6, 1.4), inverted=True),
    "inverted sphere": Sphere((0.2, -0.1, 0.1), 0.7, inverted=True),
    "inverted tube": Tube(START, END, 0.3, 0.8, inverted=True),
    "union": Sphere((-0.4, 0.0, 0.0), 0.5) | Tube(START, END, 0.3, 0.8) | Cuboid((0.5, 0.5, 0.5), (0.4, 0.4, 0.4)),
    "union with an inverted part": Sphere((0.0, 0.0, 0.0), 0.3) | Sphere((0.0, 0.0, 0.0), 0.9, inverted=True),
}  # fmt: skip

WITHOUT_RECORDS = {
    "torus": Torus((0.0, 0.0, 0.0), 0.6, 0.2),
    "rounded cuboid": Cuboid((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), fillet=0.1),
    "rounded cylinder": Cylinder(START, END, 0.5, fillet=0.1),
    "rounded tube": Tube(START, END, 0.3, 0.8, fillet=0.1),
    "difference": Sphere((0.0, 0.0, 0.0), 0.7) - Sphere((0.0, 0.0, 0.0), 0.3),
    "intersection": Sphere((0.0, 0.0, 0.0), 0.7) & Sphere((0.3, 0.0, 0.0), 0.7),
    "union with a torus": Sphere((0.0, 0.0, 0.0), 0.3) | Torus((0.0, 0.0, 0.0), 0.6, 0.2),
}  # fmt: skip


def _points(n: int = 20000) -> np.ndarray:
    return np.random.default_rng(3).uniform(-1.3, 1.3, (3, n))


SOURCE = """
#include "simgeometry/kernels/solid_records.cuh"
template <typename Real>
__global__ void find(Array2D<Real> records, Array2D<Real> p, Array1D<long long> found) {
    const long long i = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (i >= found.shape[0]) return;
    found(i) = simgeometry_containing_record(records, records.shape[0], p(0, i), p(1, i), p(2, i));
}
"""


def _emulated(records: np.ndarray, points: np.ndarray, dtype: type) -> np.ndarray:
    """The records found by the CUDA header, compiled as C++."""
    from cunumpy.kernel_testing import emulate_cuda_kernel, emulation_compiler
    from cunumpy.kernels import CudaKernelTemplate, source_roots

    if emulation_compiler() is None:
        pytest.skip("no C++ compiler")
    kernel = CudaKernelTemplate(SOURCE, "find", include_dirs=source_roots("simgeometry"))  # fmt: skip
    found = np.full(points.shape[1], -9, dtype=np.int64)
    emulate_cuda_kernel(
        kernel.instantiate(Real=dtype),
        records.astype(dtype),
        np.ascontiguousarray(points, dtype=dtype),
        found,
        n_threads=found.size,
    )
    return found


@pytest.mark.parametrize("name", SHAPES)
def test_the_records_contain_the_points_of_the_shape(name: str) -> None:
    shape, points = SHAPES[name], _points()
    records = solid_records(shape)
    assert records is not None and records.shape[1] == len(RECORD_COLUMNS)
    expected = np.asarray(shape.contains_points(points))
    assert 0.02 < expected.mean() < 0.98
    np.testing.assert_array_equal(containing_record(records, points) >= 0, expected)
    # in other units: cells of 1e-3 from a corner
    origin, length = (-1.3, -1.2, -1.1), 1e-3
    scaled = (points - np.array(origin)[:, None]) / length
    np.testing.assert_array_equal(
        containing_record(scale_records(records, origin, length), scaled) >= 0, expected
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_the_cuda_header_finds_the_same_records(dtype: type) -> None:
    points = _points()
    records = np.concatenate([solid_records(SHAPES[n]) for n in ("sphere", "cone", "tube", "cuboid", "inverted sphere")])  # fmt: skip
    expected = containing_record(records, points)
    assert set(np.unique(expected)) == {0, 1, 2, 3, 4}
    # a float32 test may differ next to a surface: leave out the points that a small
    # step moves into another record
    away = np.ones(expected.size, dtype=bool)
    if dtype is np.float32:
        for axis in range(3):
            for step in (-1e-5, 1e-5):
                moved = points.copy()
                moved[axis] += step
                away &= containing_record(records, moved) == expected
        assert away.mean() > 0.99
    found = _emulated(records, points, dtype)
    np.testing.assert_array_equal(found[away], expected[away])


@pytest.mark.parametrize("name", WITHOUT_RECORDS)
def test_other_shapes_have_no_records(name: str) -> None:
    assert solid_records(WITHOUT_RECORDS[name]) is None


def test_a_subclass_has_no_records() -> None:
    class Dented(Sphere):
        """A sphere that contains other points."""

    assert solid_records(Dented((0.0, 0.0, 0.0), 1.0)) is None
