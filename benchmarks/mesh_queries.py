"""Point-in-mesh and first-hit queries: the host kernels against the CUDA ones.

For a sphere of triangles, random points (``contains_points``) and random
segments (``crossings``) are timed three ways: the Pyccel kernel on the host,
the CUDA kernel alone, and the two query paths end to end, the device one
against the host fallback it replaces (the CuPy arrays copied to the host, the
host kernels, and the results copied back). Every pair of results is compared,
so a speedup is never reported for a wrong answer.

    uv run python benchmarks/mesh_queries.py

The CUDA columns need CuPy and a GPU; without them the script measures the host
kernels only.
"""

from __future__ import annotations

import os
import time

import cunumpy as xp
import numpy as np

from simgeometry.objects.triangle_mesh import uv_sphere

#: Points and segments per call.
COUNT = 1_000_000
#: Calls timed; the best one is reported (the machine is shared).
REPEATS = 5
#: The sphere's latitudes and longitudes.
RESOLUTION = (32, 64)


def _as_numpy(array):
    """``array`` as a NumPy array, wherever it lives."""
    return np.asarray(xp.to_numpy(array))


def _agree(host, device) -> bool:
    """Whether two results agree: exactly for masks and faces, to rounding for floats."""
    host, device = np.asarray(host), np.asarray(device)
    if np.issubdtype(host.dtype, np.floating):
        return np.allclose(host, device, rtol=0.0, atol=1e-12, equal_nan=True)
    return np.array_equal(host, device)


def best(function, repeats: int = REPEATS) -> float:
    """Seconds of the fastest of ``repeats`` calls, after one warm-up."""
    function()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return min(times)


def main():
    mesh = uv_sphere(1.0, *RESOLUTION)
    rng = np.random.default_rng(0)
    points = rng.uniform(-2.0, 2.0, (3, COUNT))
    starts = rng.uniform(-2.0, 2.0, (3, COUNT))
    ends = starts + rng.uniform(-0.5, 0.5, (3, COUNT))

    try:
        import cupy as cp
    except ImportError:
        cp = None

    grid = mesh.grid
    print(
        f"{mesh.n_faces} faces, {int(np.prod(grid.cells))} cells, "
        f"{grid.faces_per_cell:.1f} faces per cell; {COUNT} queries, best of {REPEATS}"
    )
    print(f"CPU threads: {os.cpu_count()}", end="")
    if cp is not None:
        print(f"; GPU: {cp.cuda.runtime.getDeviceProperties(0)['name'].decode()}")
    else:
        print("; no CuPy, the CUDA columns are skipped")

    from simgeometry.kernels.mesh_first_hits import kernel as first_hits
    from simgeometry.kernels.mesh_inside import kernel as inside_kernel

    host_hits_args = (
        starts,
        ends,
        mesh.vertices,
        mesh.faces,
        grid.lower,
        grid.spacing,
        grid.cells,
        grid.cell_start,
        grid.cell_faces,
    )
    host_inside_args = (
        points,
        mesh.vertices,
        mesh.faces,
        grid.lower,
        grid.spacing,
        grid.cells,
        grid.cell_start,
        grid.cell_faces,
        grid.node_inside,
    )
    fraction = np.full(COUNT, 2.0)
    face = np.full(COUNT, -1, dtype=np.int64)
    inside = np.zeros(COUNT, dtype=bool)
    times = {
        "first hits, host": best(
            lambda: first_hits(*host_hits_args, 1e-12, fraction, face)
        ),
        "inside, host": best(lambda: inside_kernel(*host_inside_args, inside)),
    }

    def sync():
        cp.cuda.runtime.deviceSynchronize()

    if cp is not None:
        dev_hits_args = tuple(cp.asarray(array) for array in host_hits_args)
        dev_inside_args = tuple(cp.asarray(array) for array in host_inside_args)
        dev_fraction = cp.full(COUNT, 2.0)
        dev_face = cp.full(COUNT, -1, dtype=cp.int64)
        dev_inside = cp.zeros(COUNT, dtype=cp.bool_)

        def cuda_hits():
            first_hits(*dev_hits_args, 1e-12, dev_fraction, dev_face)
            sync()

        def cuda_inside():
            inside_kernel(*dev_inside_args, dev_inside)
            sync()

        times["first hits, CUDA"] = best(cuda_hits)
        times["inside, CUDA"] = best(cuda_inside)
        assert np.array_equal(face, cp.asnumpy(dev_face))
        assert np.array_equal(inside, cp.asnumpy(dev_inside))

    for name, seconds in times.items():
        print(f"  {name:22s} {seconds * 1e3:8.2f} ms")
    if cp is not None:
        for query in ("first hits", "inside"):
            host, device = times[f"{query}, host"], times[f"{query}, CUDA"]
            print(f"  {query:22s} CUDA {host / device:5.2f}x the host kernel")

    # the query paths end to end: the device one against the host fallback
    previous = xp.get_backend()
    xp.set_backend("cupy")
    try:
        dev_points, dev_starts, dev_ends = (
            cp.asarray(points),
            cp.asarray(starts),
            cp.asarray(ends),
        )

        def host_fallback_points():
            xp.set_backend("numpy")
            try:
                mask = mesh.contains_points(points)
            finally:
                xp.set_backend("cupy")
            return (cp.asarray(mask),)

        def host_fallback_crossings():
            xp.set_backend("numpy")
            try:
                hits = mesh.crossings(starts, ends)
            finally:
                xp.set_backend("cupy")
            return cp.asarray(hits.hit), cp.asarray(hits.fraction)

        def device_points():
            mask = mesh.contains_points(dev_points)
            sync()
            return (mask,)

        def device_crossings():
            hits = mesh.crossings(dev_starts, dev_ends)
            sync()
            return hits.hit, hits.fraction

        for query, fallback, device in (
            ("contains_points", host_fallback_points, device_points),
            ("crossings", host_fallback_crossings, device_crossings),
        ):
            t_fallback, t_device = best(fallback), best(device)
            host_result = fallback()
            device_result = device()
            same = all(
                _agree(_as_numpy(a), _as_numpy(b))
                for a, b in zip(host_result, device_result)
            )
            print(
                f"  {query:22s} fallback {t_fallback * 1e3:8.2f} ms  "
                f"device {t_device * 1e3:8.2f} ms  {t_fallback / t_device:5.2f}x  "
                f"same: {same}"
            )
    finally:
        xp.set_backend(previous)


if __name__ == "__main__":
    main()
