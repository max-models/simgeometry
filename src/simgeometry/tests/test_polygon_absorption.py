"""The swept polygon absorption: absorb_polygons_2d and the packed polygon objects."""

from __future__ import annotations

import importlib.util

import cunumpy as xp
import numpy as np
import pytest

from simgeometry.kernels.absorb_polygons_2d import kernel as absorb_polygons_2d
from simgeometry.kernels.contains_polygon_2d import kernel as contains_polygon_2d
from simgeometry.objects import Aperture2D, Circle, Polygon
from simgeometry.polygon_objects import _c_ordered, object_polygons, polygon_objects

# two plates of an aperture (one object), a triangle, and an inverted square
PLATE_LOW = [(4.0, 0.0), (4.0, 3.0), (5.0, 3.0), (5.0, 0.0)]
PLATE_HIGH = [(4.0, 7.0), (4.0, 10.0), (5.0, 10.0), (5.0, 7.0)]
TRIANGLE = [(7.0, 4.0), (8.0, 6.0), (9.0, 4.0)]
SQUARE = [(1.0, 1.0), (1.0, 9.0), (9.5, 9.0), (9.5, 1.0)]

IMPLEMENTATIONS = [
    "numpy",
    "python",  # the uncompiled source of the Pyccel version
    pytest.param(
        "pyccel",
        marks=pytest.mark.skipif(
            importlib.util.find_spec("pyccel") is None, reason="needs pyccel"
        ),
    ),
]


def _objects(polygon_sets, inverted):
    vertices, offsets, first, last = [], [0], [], []
    for polygons in polygon_sets:
        first.append(len(offsets) - 1)
        for polygon in polygons:
            vertices.extend(polygon)
            offsets.append(offsets[-1] + len(polygon))
        last.append(len(offsets) - 1)
    lower = np.array([np.min(np.concatenate(p), axis=0) for p in polygon_sets])
    upper = np.array([np.max(np.concatenate(p), axis=0) for p in polygon_sets])
    return (
        np.asarray(vertices, dtype=float),
        np.asarray(offsets, dtype=np.int64),
        np.asarray(first, dtype=np.int64),
        np.asarray(last, dtype=np.int64),
        np.asarray(inverted, dtype=np.int64),
        lower,
        upper,
        np.asarray([1 - flag for flag in inverted], dtype=np.int64),
    )


OBJECTS = _objects([[PLATE_LOW, PLATE_HIGH], [TRIANGLE], [SQUARE]], [0, 0, 1])


def _absorb(implementation, end, start, rows, use_start, sweep_length, objects, alive):
    alive = alive.copy()
    hit = np.full(rows.shape[0], 99, dtype=np.int64)
    with xp.kernels.use_host_kernel_implementation(implementation):
        absorb_polygons_2d(
            end, start, rows, use_start, sweep_length, *objects, alive, hit
        )
    return alive, hit


def _random_steps(n, seed, step=1.5):
    rng = np.random.default_rng(seed)
    start = rng.uniform(0.0, 10.0, (2, n))
    end = start + rng.normal(scale=step, size=(2, n))
    return start, end


def _point_segment_distance(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    length2 = dx * dx + dy * dy
    t = np.clip(
        ((px - ax) * dx + (py - ay) * dy) / np.where(length2 > 0.0, length2, 1.0),
        0.0,
        1.0,
    )
    t = np.where(length2 > 0.0, t, 0.0)
    return np.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _step_edge_distance(start, end, objects):
    """Smallest distance from each marker step (or point) to a polygon edge."""
    vertices, offsets = objects[0], objects[1]
    x0, y0, x1, y1 = start[0], start[1], end[0], end[1]
    best = np.full(x0.shape, np.inf)
    for polygon in range(offsets.shape[0] - 1):
        begin, stop = int(offsets[polygon]), int(offsets[polygon + 1])
        for vertex in range(begin, stop):
            ax, ay = vertices[vertex]
            bx, by = vertices[begin if vertex + 1 == stop else vertex + 1]
            o1 = (bx - ax) * (y0 - ay) - (by - ay) * (x0 - ax)
            o2 = (bx - ax) * (y1 - ay) - (by - ay) * (x1 - ax)
            o3 = (x1 - x0) * (ay - y0) - (y1 - y0) * (ax - x0)
            o4 = (x1 - x0) * (by - y0) - (y1 - y0) * (bx - x0)
            crosses = ((o1 > 0) != (o2 > 0)) & ((o3 > 0) != (o4 > 0))
            distance = np.minimum.reduce(
                [
                    _point_segment_distance(x0, y0, ax, ay, bx, by),
                    _point_segment_distance(x1, y1, ax, ay, bx, by),
                    _point_segment_distance(ax, ay, x0, y0, x1, y1),
                    _point_segment_distance(bx, by, x0, y0, x1, y1),
                ]
            )
            best = np.minimum(best, np.where(crosses, 0.0, distance))
    return best


#: float32 rounding tolerance relative to the geometry span for CUDA comparisons.
FLOAT32_TOLERANCE = 1e-5


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("implementation", IMPLEMENTATIONS[1:])
@pytest.mark.parametrize("use_start", [0, 1])
def test_pyccel_version_matches_numpy(implementation, use_start, dtype):
    n = 1500
    start, end = _random_steps(n, seed=1)
    start, end = start.astype(dtype), end.astype(dtype)
    alive = np.random.default_rng(2).random(n) > 0.1
    rows = np.flatnonzero(np.random.default_rng(3).random(n) > 0.3)
    results = [
        _absorb(name, end, start, rows, use_start, 3.0, OBJECTS, alive)
        for name in (implementation, "numpy")
    ]
    np.testing.assert_array_equal(results[0][0], results[1][0])
    np.testing.assert_array_equal(results[0][1], results[1][1])
    hit = results[0][1]
    assert set(np.unique(hit)) == {-1, 0, 1, 2}
    # dead rows are never hit, and every hit row dies
    np.testing.assert_array_equal(hit[~alive[rows]], -1)
    assert not results[0][0][rows[hit >= 0]].any()
    if dtype is np.float32:
        # both host versions compute in float64, so the float32 storage gives
        # exactly the float64 result of the same rounded positions
        expected_alive, expected_hit = _absorb(
            "numpy",
            end.astype(np.float64),
            start.astype(np.float64),
            rows,
            use_start,
            3.0,
            OBJECTS,
            alive,
        )
        np.testing.assert_array_equal(results[0][0], expected_alive)
        np.testing.assert_array_equal(results[0][1], expected_hit)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_steps_through_thin_plates_and_corners_are_caught_exactly(implementation):
    objects = _objects([[PLATE_LOW, PLATE_HIGH], [TRIANGLE]], [0, 0])
    steps = {
        # (start, end): the object it hits (-1: none)
        ((3.0, 1.0), (6.0, 1.0)): 0,  # through a plate, ends beyond it
        ((3.9, 3.05), (4.1, 2.95)): 0,  # clips the plate's corner
        ((3.0, 5.0), (6.0, 5.0)): -1,  # through the aperture
        ((3.0, 2.0), (6.5, 5.0)): 0,  # the plate before the triangle
        ((6.5, 5.0), (9.5, 5.0)): 1,  # through the triangle
        ((6.0, 6.5), (10.0, 6.5)): -1,  # above the triangle
        ((4.5, 5.0), (4.5, 1.5)): 0,  # ends inside, from the gap
    }
    start = np.array([s for s, _ in steps]).T.copy()
    end = np.array([e for _, e in steps]).T.copy()
    rows = np.arange(len(steps), dtype=np.int64)
    alive = np.ones(len(steps), dtype=bool)
    absorbed, hit = _absorb(implementation, end, start, rows, 1, 10.0, objects, alive)
    np.testing.assert_array_equal(hit, list(steps.values()))
    np.testing.assert_array_equal(absorbed, hit < 0)
    # without the step only the end counts
    _, hit = _absorb(implementation, end, start, rows, 0, 10.0, objects, alive)
    np.testing.assert_array_equal(hit, [-1, 0, -1, -1, -1, -1, 0])
    # a step longer than the sweep length (wrapped) counts by its end only
    _, hit = _absorb(implementation, end, start, rows, 1, 0.5, objects, alive)
    np.testing.assert_array_equal(hit, [-1, 0, -1, -1, -1, -1, 0])


def test_ends_match_contains_polygon():
    """Without a step the test is the even-odd rule of contains_polygon_2d."""
    rng = np.random.default_rng(4)
    points = rng.uniform(-1.0, 11.0, (2, 3000))
    rows = np.arange(3000, dtype=np.int64)
    alive, hit = _absorb(
        "numpy", points, points, rows, 0, 0.0, OBJECTS, np.ones(3000, dtype=bool)
    )
    inside = np.zeros((3, 3000), dtype=bool)
    for k, (polygons, inverted) in enumerate(
        [([PLATE_LOW, PLATE_HIGH], 0), ([TRIANGLE], 0), ([SQUARE], 1)]
    ):
        for polygon in polygons:
            mask = np.empty(3000, dtype=bool)
            contains_polygon_2d(points, mask, np.asarray(polygon, dtype=float), 0)
            inside[k] |= mask
        if inverted:
            inside[k] = ~inside[k]
    first = np.where(inside.any(axis=0), np.argmax(inside, axis=0), -1)
    np.testing.assert_array_equal(hit, first)
    np.testing.assert_array_equal(alive, first < 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("use_start", [0, 1])
def test_cuda_version_matches_numpy_in_emulation(use_start, dtype):
    """The CUDA source, compiled as C++ and run serially, against the NumPy version.

    float64 agrees exactly. float32 computes the hit test in float32 (geometry
    cast to float), so it agrees exactly for markers whose steps stay more than
    ``FLOAT32_TOLERANCE`` times the geometry span away from every edge; within
    that tolerance a near-edge classification may differ.
    """
    from cunumpy.kernel_testing import emulate_cuda_kernel, emulation_compiler

    if emulation_compiler() is None:
        pytest.skip("no C++ compiler")
    n = 400
    start, end = _random_steps(n, seed=13)
    start, end = start.astype(dtype), end.astype(dtype)
    rows = np.flatnonzero(np.random.default_rng(14).random(n) > 0.2).astype(np.int64)
    alive = np.random.default_rng(15).random(n) > 0.1
    expected_alive, expected_hit = _absorb(
        "numpy", end, start, rows, use_start, 3.0, OBJECTS, alive
    )
    emulated_alive = alive.astype(np.int8)
    hit = np.full(rows.shape[0], 99, dtype=np.int64)
    instance = absorb_polygons_2d.cuda_kernel.instantiate(Real=np.dtype(dtype).type)
    emulate_cuda_kernel(
        instance,
        end,
        start,
        rows,
        use_start,
        3.0,
        *OBJECTS,
        emulated_alive,
        hit,
        n_threads=rows.shape[0],
    )
    if dtype is np.float64:
        np.testing.assert_array_equal(emulated_alive.astype(bool), expected_alive)
        np.testing.assert_array_equal(hit, expected_hit)
        assert set(np.unique(expected_hit)) == {-1, 0, 1, 2}
        return
    span = float(np.max(OBJECTS[0]) - np.min(OBJECTS[0]))
    tolerance = FLOAT32_TOLERANCE * span
    start_for_distance = start if use_start else end
    distance = _step_edge_distance(start_for_distance, end, OBJECTS)[rows]
    away = distance > tolerance
    assert away.sum() > 0.5 * rows.shape[0]
    np.testing.assert_array_equal(
        emulated_alive.astype(bool)[rows[away]], expected_alive[rows[away]]
    )
    np.testing.assert_array_equal(hit[away], expected_hit[away])
    assert set(np.unique(expected_hit)) == {-1, 0, 1, 2}
    not_rows = np.ones(n, dtype=bool)
    not_rows[rows] = False
    np.testing.assert_array_equal(
        emulated_alive.astype(bool)[not_rows], alive[not_rows]
    )


def test_cuda_float32_near_edge_differences_stay_within_the_rounding_tolerance():
    """float32 CUDA agrees away from edges; only points within the tolerance may differ."""
    from cunumpy.kernel_testing import emulate_cuda_kernel, emulation_compiler

    if emulation_compiler() is None:
        pytest.skip("no C++ compiler")
    objects = _objects([[TRIANGLE]], [0])
    xs = np.linspace(7.1, 7.9, 41)
    ys = 4.0 + 2.0 * (xs - 7.0)
    offsets = np.array([-1e-2, -1e-5, -1e-7, -1e-8, 0.0, 1e-8, 1e-7, 1e-5, 1e-2])
    points = np.vstack(
        [
            np.repeat(xs, offsets.size),
            np.repeat(ys, offsets.size) + np.tile(offsets, xs.size),
        ]
    ).astype(np.float32)
    n = points.shape[1]
    rows = np.arange(n, dtype=np.int64)
    expected_alive, expected_hit = _absorb(
        "numpy", points, points, rows, 0, 0.0, objects, np.ones(n, dtype=bool)
    )
    hit = np.full(n, 99, dtype=np.int64)
    instance = absorb_polygons_2d.cuda_kernel.instantiate(Real=np.float32)
    emulate_cuda_kernel(
        instance,
        points,
        points,
        rows,
        0,
        0.0,
        *objects,
        np.ones(n, dtype=np.int8),
        hit,
        n_threads=n,
    )
    span = float(np.max(objects[0]) - np.min(objects[0]))
    tolerance = FLOAT32_TOLERANCE * span
    distance = _step_edge_distance(points, points, objects)
    away = distance > tolerance
    np.testing.assert_array_equal(hit[away], expected_hit[away])
    differing = hit != expected_hit
    assert np.all(distance[differing] <= tolerance)


def test_polygon_objects_pack_polygons_and_apertures_only():
    aperture = Aperture2D.slit(4.5, 2.0, 1.0, 3.0, axis=0, position=5.0)
    triangle = Polygon(TRIANGLE)
    circle = Circle(midpoint=(2.0, 2.0), radius=0.5)
    square = Polygon(SQUARE, inverted=True)
    packed = polygon_objects([aperture, circle, triangle, square])
    assert packed.index == (0, 2, 3)
    assert packed.slot(1) is None and packed.slot(2) == 1
    np.testing.assert_array_equal(packed.first_host, [0, 2, 3])
    np.testing.assert_array_equal(packed.last_host, [2, 3, 4])
    np.testing.assert_array_equal(packed.inverted_host, [0, 0, 1])
    np.testing.assert_array_equal(xp.to_numpy(packed.boxed), [1, 1, 0])
    assert len(object_polygons(aperture)) == 2 and object_polygons(circle) is None
    # cached by identity, and None without polygons
    assert polygon_objects([aperture, circle, triangle, square]) is packed
    assert polygon_objects([circle]) is None and polygon_objects([]) is None
    assert polygon_objects([aperture, triangle], skip=frozenset({0})).index == (1,)


def test_absorb_takes_a_step_longer_than_the_plate_thickness():
    """A slit: one marker passes the aperture, one jumps over a plate and is taken."""
    aperture = Aperture2D.slit(4.5, 2.0, 0.1, 5.0, axis=0, position=5.0)
    circle = Circle(midpoint=(8.0, 5.0), radius=0.5)  # not a polygon: ignored
    triangle = Polygon(TRIANGLE)
    packed = polygon_objects([circle, aperture, triangle])
    start = np.array([[3.0, 3.0, 3.0, 6.5], [5.0, 1.0, 9.0, 5.2]])
    end = np.array([[6.0, 6.0, 6.0, 9.5], [5.0, 1.0, 9.0, 5.2]])
    alive = np.ones(4, dtype=bool)
    hit = packed.absorb(end, alive, start=start)
    np.testing.assert_array_equal(hit, [-1, 0, 0, 1])
    np.testing.assert_array_equal(alive, [True, False, False, False])
    assert [packed.index[k] for k in hit[hit >= 0]] == [1, 1, 2]
    # by the end points only, nothing ends in a plate
    alive = np.ones(4, dtype=bool)
    np.testing.assert_array_equal(packed.absorb(end, alive), [-1, -1, -1, -1])
    # a subset of rows, and a sweep length shorter than the steps
    alive = np.ones(4, dtype=bool)
    hit = packed.absorb(end, alive, start=start, rows=np.array([1, 3]))
    np.testing.assert_array_equal(hit, [0, 1])
    alive = np.ones(4, dtype=bool)
    hit = packed.absorb(end, alive, start=start, sweep_length=1.0)
    np.testing.assert_array_equal(hit, [-1, -1, -1, -1])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_absorb_takes_a_single_column_with_fortran_strides(dtype):
    packed = polygon_objects([Polygon(TRIANGLE)])
    points = np.array([[8.0, 0.0], [5.0, 0.0]], dtype=dtype)[:, [0]]  # (2, 1)
    start = np.array([[6.0, 0.0], [5.0, 0.0]], dtype=dtype)[:, [0]]
    hit = packed.absorb(points, np.ones(1, dtype=bool), start=start)
    np.testing.assert_array_equal(hit, [0])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_marker_dtypes_float32_and_float64(dtype):
    """Both marker dtypes pass through absorb and the kernel without a float64 copy."""
    packed = polygon_objects([Polygon(TRIANGLE)])
    start = np.array([[6.0], [5.0]], dtype=dtype)
    end = np.array([[8.0], [5.0]], dtype=dtype)
    assert _c_ordered(end) is end  # C-contiguous points are not copied or cast
    alive = np.ones(1, dtype=bool)
    hit = packed.absorb(end, alive, start=start)
    np.testing.assert_array_equal(hit, [0])
    np.testing.assert_array_equal(alive, [False])
    # the float32 and float64 paths classify the same steps the same way
    expected = packed.absorb(
        end.astype(np.float64), np.ones(1, dtype=bool), start=start.astype(np.float64)
    )
    np.testing.assert_array_equal(hit, expected)
    # direct kernel call in both dtypes and implementations
    for name in ("numpy", "python", "pyccel"):
        if name == "pyccel" and importlib.util.find_spec("pyccel") is None:
            continue
        absorbed, hits = _absorb(
            name,
            end,
            start,
            np.array([0], dtype=np.int64),
            1,
            3.0,
            OBJECTS,
            np.ones(1, dtype=bool),
        )
        assert hits[0] >= 0 and not absorbed.any()


NON_FLOAT_DTYPES = [np.int64, np.int32, np.float16, np.complex128, np.bool_]


@pytest.mark.parametrize("implementation", ["numpy", "pyccel"])
def test_marker_dtypes_are_rejected(implementation):
    """Non-floating or mixed positions/start dtypes raise TypeError."""
    if implementation == "pyccel" and importlib.util.find_spec("pyccel") is None:
        pytest.skip("needs pyccel")
    packed = polygon_objects([Polygon(TRIANGLE)])
    points = np.array([[8.0], [5.0]])
    alive = np.ones(1, dtype=bool)
    for dtype in NON_FLOAT_DTYPES:
        with pytest.raises(TypeError, match="float32 or float64"):
            packed.absorb(points.astype(dtype), alive)
        with pytest.raises(TypeError, match="float32 or float64"):
            packed.absorb(points, alive, start=points.astype(dtype))
    with pytest.raises(TypeError, match="same dtype"):
        packed.absorb(points, alive, start=points.astype(np.float32))
    rows = np.array([0], dtype=np.int64)
    hit = np.full(1, 99, dtype=np.int64)
    dtype_message = "float32 or float64" if implementation == "numpy" else None
    mismatch_message = "same dtype" if implementation == "numpy" else None
    with xp.kernels.use_host_kernel_implementation(implementation):
        for dtype in NON_FLOAT_DTYPES:
            with pytest.raises(TypeError, match=dtype_message):
                absorb_polygons_2d(
                    points.astype(dtype),
                    points.astype(dtype),
                    rows,
                    0,
                    0.0,
                    *OBJECTS,
                    alive.copy(),
                    hit,
                )
        with pytest.raises(TypeError, match=mismatch_message):
            absorb_polygons_2d(
                points.astype(np.float32),
                points,
                rows,
                0,
                0.0,
                *OBJECTS,
                alive.copy(),
                hit,
            )
        with pytest.raises(TypeError, match=mismatch_message):
            absorb_polygons_2d(
                points,
                points.astype(np.float32),
                rows,
                0,
                0.0,
                *OBJECTS,
                alive.copy(),
                hit,
            )


def test_cuda_template_rejects_non_float_marker_dtypes():
    """The CUDA template only instantiates float32 and float64 markers."""
    template = absorb_polygons_2d.cuda_kernel
    for dtype in NON_FLOAT_DTYPES:
        with pytest.raises(TypeError, match="float32 or float64"):
            template.instantiate(Real=dtype)
    assert template.deduced == {"Real": "positions"}
    for dtype in (np.float32, np.float64):
        assert template.instantiate(Real=dtype).template_args == (dtype,)


def test_absorb_rejects_boolean_or_float_rows():
    """Rows are integer indices: boolean masks and floats raise, int32 is cast."""
    packed = polygon_objects([Polygon(TRIANGLE)])
    points = np.array([[8.0, 1.0, 8.0], [5.0, 5.0, 5.0]])
    alive = np.ones(3, dtype=bool)
    for rows in (
        np.array([True, False, True]),
        np.array([0.9, 2.7]),
        np.array([0.0, np.nan]),
    ):
        with pytest.raises(TypeError, match="rows must be integer"):
            packed.absorb(points, alive.copy(), rows=rows)
    hit = packed.absorb(points, alive.copy(), rows=np.array([0, 2], dtype=np.int32))
    np.testing.assert_array_equal(hit, [0, 0])
    for rows in ([], (), np.zeros(0, dtype=bool), np.zeros(0, dtype=float)):
        hit = packed.absorb(points, alive.copy(), rows=rows)
        assert hit.shape == (0,) and hit.dtype == np.int64


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_absorb_empty_rows_and_non_finite_positions(dtype):
    """No rows is a no-op; NaN and inf positions are never absorbed."""
    packed = polygon_objects([Polygon(TRIANGLE)])
    alive = np.array([True, True, True])
    positions = np.array([[np.nan, np.inf, 8.0], [5.0, 5.0, -np.inf]], dtype=dtype)
    hit = packed.absorb(positions, alive)
    np.testing.assert_array_equal(hit, [-1, -1, -1])
    np.testing.assert_array_equal(alive, [True, True, True])
    hit = packed.absorb(positions, alive, rows=np.zeros(0, dtype=np.int64))
    assert hit.shape == (0,) and hit.dtype == np.int64
    np.testing.assert_array_equal(alive, [True, True, True])


def test_the_cuda_versions_are_templates_over_the_marker_dtype():
    assert absorb_polygons_2d.cuda_kernel.deduced == {"Real": "positions"}
    assert absorb_polygons_2d.cuda_kernel.parameter_names[:2] == ("positions", "start")


FAKE_CUPY_CODE = """
import cunumpy as xp
import numpy as np
from cunumpy.kernel_testing import emulated_launches

from simgeometry.kernels.absorb_polygons_2d import kernel as absorb_kernel
from simgeometry.objects import Aperture2D, Polygon
from simgeometry.polygon_objects import polygon_objects

objects = [Aperture2D.slit(4.5, 2.0, 0.1, 5.0, position=5.0), Polygon(
    [(7.0, 4.0), (8.0, 6.0), (9.0, 4.0)])]
rng = np.random.default_rng(0)
start = rng.uniform(0.0, 10.0, (2, 300))
end = start + rng.normal(scale=1.5, size=(2, 300))
results = {}
for backend in ("numpy", "cupy"):
    with xp.use_backend(backend, strict=True), emulated_launches():
        packed = polygon_objects(objects)
        alive = xp.ones(300, dtype=bool)
        hit = packed.absorb(xp.asarray(end), alive, start=xp.asarray(start))
        assert (backend == "cupy") == xp.is_gpu(hit)
        results[backend] = (xp.to_numpy(hit), xp.to_numpy(alive))
assert set(np.unique(results["numpy"][0])) == {-1, 0, 1}
for a, b in zip(results["numpy"], results["cupy"]):
    assert np.array_equal(a, b)
# float32 path on well-separated points (away from the edges): no float64 copy
points32 = np.array([[8.0, 2.0, 7.5, 9.5], [5.0, 2.0, 5.5, 4.0]], dtype=np.float32)
single = polygon_objects([Polygon([(7.0, 4.0), (8.0, 6.0), (9.0, 4.0)])])
for backend in ("numpy", "cupy"):
    with xp.use_backend(backend, strict=True), emulated_launches():
        alive = xp.ones(4, dtype=bool)
        hit = single.absorb(xp.asarray(points32), alive)
        assert (backend == "cupy") == xp.is_gpu(hit)
        assert xp.to_numpy(hit).tolist() == [0, -1, -1, -1]
        assert xp.to_numpy(alive).tolist() == [False, True, True, True]
# direct kernel calls with fake CuPy arrays reject non-float and mixed dtypes
with xp.use_backend("cupy", strict=True), emulated_launches():
    packed_tri = polygon_objects([Polygon([(7.0, 4.0), (8.0, 6.0), (9.0, 4.0)])])
    object_args = [xp.asarray(a) for a in packed_tri.kernel_arguments()]
    rows = xp.asarray(np.array([0], dtype=np.int64))
    p64 = np.array([[8.0], [5.0]])
    p32 = p64.astype(np.float32)
    bad = {
        "int64": (p64.astype(np.int64), p64.astype(np.int64)),
        "int32": (p64.astype(np.int32), p64.astype(np.int32)),
        "float16": (p64.astype(np.float16), p64.astype(np.float16)),
        "complex128": (p64.astype(np.complex128), p64.astype(np.complex128)),
        "bool": (p64.astype(bool), p64.astype(bool)),
        "mixed32_64": (p32, p64),
        "mixed64_32": (p64, p32),
    }
    for name, (pos, st) in bad.items():
        hit = xp.full(1, 99, dtype=xp.int64)
        alive = xp.ones(1, dtype=xp.int8)
        try:
            absorb_kernel(
                xp.asarray(pos), xp.asarray(st), rows, 0, 0.0, *object_args,
                xp.asarray(alive), hit,
            )
        except TypeError:
            pass
        else:
            raise AssertionError(f"CUDA kernel accepted {name}")
print("ok")
"""


def test_absorb_on_the_cupy_backend_matches_numpy():
    """The CUDA path of absorb (fake CuPy, emulated launches) against the host path."""
    from cunumpy.kernel_testing import emulation_compiler, run_in_fake_cupy_subprocess

    if emulation_compiler() is None:
        pytest.skip("no C++ compiler")
    result = run_in_fake_cupy_subprocess(FAKE_CUPY_CODE, timeout=300)
    assert "ok" in result.stdout
