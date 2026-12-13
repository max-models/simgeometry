// The CUDA version (GPU) of the mesh_first_hits kernel;
// mesh_first_hits_pyccel.py next to this file is the Pyccel version (CPU), with
// the same arguments: one thread per segment. The segment is clipped to the
// grid's box and its cells are visited in order (Amanatides and Woo); the
// triangles of every cell are tested with the same arithmetic as the host
// versions (simgeometry_triangle_fraction), and the walk stops as soon as the
// nearest hit so far lies before the cell's exit. A hit at a fraction t with
// t_min < t <= 1 counts; without one, fraction is 2 and face is -1.

#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"
#include "simgeometry/kernels/triangle_hit.cuh"

extern "C" __global__
void mesh_first_hits(
    Array2D<double> starts,
    Array2D<double> ends,
    Array2D<double> vertices,
    Array2D<long long> faces,
    Array1D<double> lower,
    Array1D<double> spacing,
    Array1D<long long> cells,
    Array1D<long long> cell_start,
    Array1D<long long> cell_faces,
    double t_min,
    Array1D<double> fraction,
    Array1D<long long> face
) {
    CUNUMPY_THREAD_1D(i, starts.shape[1]);
    const long long nx = cells(0);
    const long long ny = cells(1);
    const long long nz = cells(2);
    fraction(i) = 2.0;
    face(i) = -1;
    const double ax = starts(0, i);
    const double ay = starts(1, i);
    const double az = starts(2, i);
    const double dx = ends(0, i) - ax;
    const double dy = ends(1, i) - ay;
    const double dz = ends(2, i) - az;
    // the segment in grid units, clipped to the grid's box
    const double gx = (ax - lower(0)) / spacing(0);
    const double gy = (ay - lower(1)) / spacing(1);
    const double gz = (az - lower(2)) / spacing(2);
    const double gdx = dx / spacing(0);
    const double gdy = dy / spacing(1);
    const double gdz = dz / spacing(2);
    double t0 = 0.0;
    double t1 = 1.0;
    bool missed = false;
    if (gdx != 0.0) {
        const double ta = -gx / gdx;
        const double tb = (static_cast<double>(nx) - gx) / gdx;
        t0 = fmax(t0, fmin(ta, tb));
        t1 = fmin(t1, fmax(ta, tb));
    } else if (gx < 0.0 || gx > static_cast<double>(nx)) {
        missed = true;
    }
    if (gdy != 0.0) {
        const double ta = -gy / gdy;
        const double tb = (static_cast<double>(ny) - gy) / gdy;
        t0 = fmax(t0, fmin(ta, tb));
        t1 = fmin(t1, fmax(ta, tb));
    } else if (gy < 0.0 || gy > static_cast<double>(ny)) {
        missed = true;
    }
    if (gdz != 0.0) {
        const double ta = -gz / gdz;
        const double tb = (static_cast<double>(nz) - gz) / gdz;
        t0 = fmax(t0, fmin(ta, tb));
        t1 = fmin(t1, fmax(ta, tb));
    } else if (gz < 0.0 || gz > static_cast<double>(nz)) {
        missed = true;
    }
    if (missed || t0 > t1) return;
    const double tc = t0;
    const double entry_x = gx + tc * gdx;
    const double entry_y = gy + tc * gdy;
    const double entry_z = gz + tc * gdz;
    long long ix = static_cast<long long>(entry_x);
    long long iy = static_cast<long long>(entry_y);
    long long iz = static_cast<long long>(entry_z);
    ix = ix < 0 ? 0 : (ix > nx - 1 ? nx - 1 : ix);
    iy = iy < 0 ? 0 : (iy > ny - 1 ? ny - 1 : iy);
    iz = iz < 0 ? 0 : (iz > nz - 1 ? nz - 1 : iz);
    // the walk: the fraction where the segment leaves the cell along each axis
    const double big = 1e300;
    long long sx = 0;
    double mx = big;
    double ddx = big;
    if (gdx > 0.0) {
        sx = 1;
        mx = (static_cast<double>(ix) + 1.0 - gx) / gdx;
        ddx = 1.0 / gdx;
    } else if (gdx < 0.0) {
        sx = -1;
        mx = (static_cast<double>(ix) - gx) / gdx;
        ddx = -1.0 / gdx;
    }
    long long sy = 0;
    double my = big;
    double ddy = big;
    if (gdy > 0.0) {
        sy = 1;
        my = (static_cast<double>(iy) + 1.0 - gy) / gdy;
        ddy = 1.0 / gdy;
    } else if (gdy < 0.0) {
        sy = -1;
        my = (static_cast<double>(iy) - gy) / gdy;
        ddy = -1.0 / gdy;
    }
    long long sz = 0;
    double mz = big;
    double ddz = big;
    if (gdz > 0.0) {
        sz = 1;
        mz = (static_cast<double>(iz) + 1.0 - gz) / gdz;
        ddz = 1.0 / gdz;
    } else if (gdz < 0.0) {
        sz = -1;
        mz = (static_cast<double>(iz) - gz) / gdz;
        ddz = -1.0 / gdz;
    }
    double best = 2.0;
    long long best_face = -1;
    while (true) {
        const long long cell = (ix * ny + iy) * nz + iz;
        for (long long entry = cell_start(cell); entry < cell_start(cell + 1); ++entry) {
            const long long candidate = cell_faces(entry);
            const double t = simgeometry_triangle_fraction(
                vertices, faces, candidate, ax, ay, az, dx, dy, dz);
            if (t > t_min && t <= 1.0 && t < best) {
                best = t;
                best_face = candidate;
            }
        }
        const double exit_t = fmin(mx, fmin(my, mz));
        if (best <= exit_t || exit_t > t1) break;
        if (mx <= my && mx <= mz) {
            ix += sx;
            mx += ddx;
            if (ix < 0 || ix >= nx) break;
        } else if (my <= mz) {
            iy += sy;
            my += ddy;
            if (iy < 0 || iy >= ny) break;
        } else {
            iz += sz;
            mz += ddz;
            if (iz < 0 || iz >= nz) break;
        }
    }
    fraction(i) = best;
    face(i) = best_face;
}
