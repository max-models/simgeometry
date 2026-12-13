// The CUDA version (GPU) of the mesh_inside kernel;
// mesh_inside_pyccel.py next to this file is the Pyccel version (CPU), with the
// same arguments: one thread per point. A point outside the grid's box is
// outside; otherwise the state of the cell node nearest to it is flipped by
// every crossing of the short segment to that node, counted with the same
// arithmetic as the host versions (simgeometry_triangle_fraction).

#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"
#include "simgeometry/kernels/triangle_hit.cuh"

extern "C" __global__
void mesh_inside(
    Array2D<double> points,
    Array2D<double> vertices,
    Array2D<long long> faces,
    Array1D<double> lower,
    Array1D<double> spacing,
    Array1D<long long> cells,
    Array1D<long long> cell_start,
    Array1D<long long> cell_faces,
    Array1D<bool> node_inside,
    Array1D<bool> inside
) {
    CUNUMPY_THREAD_1D(i, points.shape[1]);
    inside(i) = false;
    const long long nx = cells(0);
    const long long ny = cells(1);
    const long long nz = cells(2);
    const double x = points(0, i);
    const double y = points(1, i);
    const double z = points(2, i);
    const double gx = (x - lower(0)) / spacing(0);
    const double gy = (y - lower(1)) / spacing(1);
    const double gz = (z - lower(2)) / spacing(2);
    if (gx < 0.0 || gy < 0.0 || gz < 0.0
        || gx > static_cast<double>(nx) || gy > static_cast<double>(ny)
        || gz > static_cast<double>(nz))
        return;
    const long long ix = gx < nx - 1 ? static_cast<long long>(gx) : nx - 1;
    const long long iy = gy < ny - 1 ? static_cast<long long>(gy) : ny - 1;
    const long long iz = gz < nz - 1 ? static_cast<long long>(gz) : nz - 1;
    long long cx = ix;
    if (gx - static_cast<double>(ix) >= 0.5) cx = ix + 1;
    long long cy = iy;
    if (gy - static_cast<double>(iy) >= 0.5) cy = iy + 1;
    long long cz = iz;
    if (gz - static_cast<double>(iz) >= 0.5) cz = iz + 1;
    // the node of the cell nearest to the point, whose state is known
    bool state = node_inside((cx * (ny + 1) + cy) * (nz + 1) + cz);
    const double qx = lower(0) + static_cast<double>(cx) * spacing(0);
    const double qy = lower(1) + static_cast<double>(cy) * spacing(1);
    const double qz = lower(2) + static_cast<double>(cz) * spacing(2);
    const long long cell = (ix * ny + iy) * nz + iz;
    for (long long entry = cell_start(cell); entry < cell_start(cell + 1); ++entry) {
        const double t = simgeometry_triangle_fraction(
            vertices, faces, cell_faces(entry), x, y, z, qx - x, qy - y, qz - z);
        if (t > 0.0 && t <= 1.0) state = !state;
    }
    inside(i) = state;
}
