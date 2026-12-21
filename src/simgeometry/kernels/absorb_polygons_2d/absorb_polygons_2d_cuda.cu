// The CUDA version (GPU) of the absorb_polygons_2d kernel;
// absorb_polygons_2d_pyccel.py next to this file is the Pyccel version (CPU),
// with the same arguments: one thread per row. The alive markers rows[i] that end inside an object, or whose step from
// start crossed one of its edges, are absorbed; hit[i] is the object met first
// (-1: none). The objects are those of simgeometry_object_hit_time.
//
// Templated on the marker element type Real (float or double), deduced from
// positions by cunumpy's CudaKernelTemplate; positions and start are both
// Real, geometry (vertices, object boxes) stays double. The double instance
// keeps the original arithmetic; the float instance computes the whole hit
// test in float (vertices and boxes cast to Real), with sweep_length cast once.

#include "cunumpy/array_view.cuh"
#include "simgeometry/kernels/polygon_hit.cuh"

template <typename Real>
__global__ void absorb_polygons_2d(
    Array2D<Real> positions,
    Array2D<Real> start,
    Array1D<long long> rows,
    int use_start,
    double sweep_length,
    Array2D<double> vertices,
    Array1D<long long> polygon_offsets,
    Array1D<long long> object_first,
    Array1D<long long> object_last,
    Array1D<long long> object_inverted,
    Array2D<double> object_lower,
    Array2D<double> object_upper,
    Array1D<long long> object_boxed,
    Array1D<char> alive,
    Array1D<long long> hit
) {
    const long long index = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (index >= rows.shape[0]) return;
    const long long marker = rows(index);
    hit(index) = -1;
    if (!alive(marker)) return;
    const Real x1 = positions(0, marker);
    const Real y1 = positions(1, marker);
    Real x0 = x1;
    Real y0 = y1;
    int sweep = 0;
    if (use_start == 1) {
        x0 = start(0, marker);
        y0 = start(1, marker);
        const Real dx = x1 - x0;
        const Real dy = y1 - y0;
        const Real limit = static_cast<Real>(sweep_length);
        if (limit > Real(0.0) && dx * dx + dy * dy <= limit * limit) sweep = 1;
    }
    Real best = Real(2.0);
    long long best_object = -1;
    for (long long obj = 0; obj < object_first.shape[0]; ++obj) {
        if (object_boxed(obj) == 1) {
            const Real lower_x = static_cast<Real>(object_lower(obj, 0));
            const Real upper_x = static_cast<Real>(object_upper(obj, 0));
            const Real lower_y = static_cast<Real>(object_lower(obj, 1));
            const Real upper_y = static_cast<Real>(object_upper(obj, 1));
            if (fmax(x0, x1) < lower_x || fmin(x0, x1) > upper_x
                || fmax(y0, y1) < lower_y || fmin(y0, y1) > upper_y)
                continue;
        }
        const Real time = simgeometry_object_hit_time<Real>(
            vertices, polygon_offsets, object_first(obj), object_last(obj),
            object_inverted(obj), x0, y0, x1, y1, sweep);
        if (time < best) {
            best = time;
            best_object = obj;
        }
    }
    hit(index) = best_object;
    if (best_object >= 0) alive(marker) = 0;
}
