"""A moved shape keeps its bounds and midpoint on the host, also on (fake) CuPy."""

from __future__ import annotations

import textwrap

import pytest

kernel_testing = pytest.importorskip("cunumpy.kernel_testing")

CODE = textwrap.dedent(
    """
    import cunumpy as xp
    import numpy as np

    from simgeometry import Circle, Cuboid, Line, Polygon, Rectangle, Sphere, Triangle

    with xp.use_backend("cupy", strict=True):
        shapes = [
            (Circle((0.0, 0.0), 1.0), (0.5, -0.25)),
            (Rectangle((0.0, 0.0), (2.0, 1.0)), (0.5, -0.25)),
            (Sphere((0.0, 0.0, 0.0), 1.0), (0.5, -0.25, 1.0)),
            (Cuboid((0.0, 0.0, 0.0), (2.0, 1.0, 1.0)), (0.5, -0.25, 1.0)),
            (Line((0.0,), (2.0,)), (0.5,)),
            (Polygon([(0, 0), (1, 0), (0, 1)]), (0.5, -0.25)),
            (Triangle([(0, 0), (1, 0), (0, 1)]), (0.5, -0.25)),
        ]
        for shape, offset in shapes:
            lower = np.asarray(shape.lower_bound, dtype=float)
            shape.translate(offset)
            for bound in (shape.lower_bound, shape.upper_bound):
                # np.asarray of a device array raises on CuPy: the bounds are host numbers
                assert all(isinstance(x, (int, float)) for x in bound), (shape, bound)
            np.testing.assert_allclose(np.asarray(shape.lower_bound), lower + offset)
            midpoint = getattr(shape, "midpoint", None)
            if isinstance(midpoint, list):
                assert all(isinstance(m, float) for m in midpoint), (shape, midpoint)
    print("ok")
    """
)


def test_translated_bounds_are_host_numbers_on_the_fake_cupy():
    result = kernel_testing.run_in_fake_cupy_subprocess(CODE, timeout=300)
    assert "ok" in result.stdout
