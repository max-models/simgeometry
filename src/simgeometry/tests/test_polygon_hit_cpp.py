"""The hit test of polygon objects for C++ kernels (`polygon_hit.hpp`) against the NumPy version."""

import ctypes
import subprocess

import cunumpy as xp
import numpy as np
import pytest
from cunumpy.kernel_testing import emulation_compiler

from simgeometry.kernels.polygon_hits import object_hit_times

pytestmark = pytest.mark.skipif(emulation_compiler() is None, reason="no C++ compiler")

PROGRAM = """
#include "simgeometry/kernels/polygon_hit.hpp"
extern "C" void hits(double* vertices, int64_t* offsets, int64_t num_polygons, int64_t first,
                     int64_t last, int64_t inverted, const double* steps, const int64_t* sweep,
                     int64_t count, double* times) {
    const simgeometry_polygons::Polygons polygons(vertices, offsets, num_polygons);
    for (int64_t k = 0; k < count; ++k)
        times[k] = polygons.hit_time(first, last, inverted == 1, steps[k], steps[count + k],
                                     steps[2 * count + k], steps[3 * count + k], (int)sweep[k]);
}
"""


@pytest.fixture(scope="module")
def hits(tmp_path_factory):
    folder = tmp_path_factory.mktemp("polygons")
    source, built = folder / "hits.cpp", folder / "hits.so"
    source.write_text(PROGRAM)
    roots = (*xp.kernels.source_roots("simgeometry"), xp.cuda.cuda_include_dir())
    includes = [f"-I{root}" for root in roots]
    command = [str(emulation_compiler()), "-std=c++17", "-O2", "-shared", "-fPIC"]
    subprocess.run([*command, *includes, source, "-o", built], check=True)
    return ctypes.CDLL(str(built)).hits


@pytest.mark.parametrize("first, last", [(0, 4), (1, 3), (2, 2)])
@pytest.mark.parametrize("inverted", [0, 1])
def test_the_cpp_hit_test_is_the_numpy_one(hits, inverted, first, last):
    """Steps into, out of, through, past and within overlapping polygons, and a NaN."""
    rng = np.random.default_rng(3)
    vertices, offsets = [], [0]
    for _ in range(4):
        num = int(rng.integers(3, 7))
        centre, radius = rng.uniform(0.5, 2.5, 2), rng.uniform(0.3, 1.0)
        angles = np.sort(rng.uniform(0.0, 2.0 * np.pi, num))
        vertices += list(centre + radius * np.c_[np.cos(angles), np.sin(angles)])
        offsets.append(offsets[-1] + num)
    vertices, offsets = np.array(vertices), np.array(offsets, dtype=np.int64)
    count = 4000
    start = rng.uniform(-0.5, 3.5, (2, count))
    end = start + rng.normal(scale=0.7, size=(2, count))
    end[0, 0] = np.nan
    steps = np.concatenate([start, end])
    sweep = (rng.random(count) < 0.7).astype(np.int64)
    times = np.empty(count)

    def pointer(array):
        return array.ctypes.data_as(ctypes.c_void_p)

    hits(
        pointer(vertices),
        pointer(offsets),
        *(ctypes.c_int64(n) for n in (4, first, last, inverted)),
        pointer(steps),
        pointer(sweep),
        ctypes.c_int64(count),
        pointer(times),
    )
    expected = object_hit_times(
        vertices, offsets, first, last, inverted, *steps, sweep == 1
    )
    np.testing.assert_allclose(times, expected, rtol=0, atol=1e-12)
    if last > first:
        for kind in (
            expected == 0.0,
            expected == 2.0,
            (0 < expected) & (expected <= 1),
        ):
            assert kind.sum() > 20
