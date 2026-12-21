// The swept polygon-object hit test on the GPU: the same arithmetic as
// object_hit_time of polygon_hit_pyccel.py (without its bounding-box skip,
// which changes no result). Included by
// absorb_polygons_2d_cuda.cu and by kernels of other packages that fuse the
// test into their own loops (#include "simgeometry/kernels/polygon_hit.cuh",
// with simgeometry's source root among the include directories). An object is the union of polygons first <= p < last of
// the (V, 2) vertices, polygon p the vertices polygon_offsets[p] <= v <
// polygon_offsets[p + 1] with the closing edge implied.
#pragma once
#include "cunumpy/array_view.cuh"

// Where along the step from (x0, y0) to (x1, y1) the marker enters the object:
// the parameter in (0, 1] of the first edge crossing (sweep == 1), else 0 if
// (x1, y1) lies in the solid, else 2 (no hit).
//
// Templated on the coordinate type Real (float or double): the vertices stay
// double, are cast to Real when read, and the whole test is in Real (a float
// instance has no double arithmetic).
template <typename Real>
__device__ inline Real simgeometry_object_hit_time(
    Array2D<double> vertices, Array1D<long long> polygon_offsets, long long first,
    long long last, long long inverted, Real x0, Real y0, Real x1, Real y1,
    int sweep) {
    bool inside = false;
    Real crossing = Real(2.0);
    const Real dx = x1 - x0;
    const Real dy = y1 - y0;
    const Real epsilon = Real(1e-16);
    for (long long polygon = first; polygon < last; ++polygon) {
        const long long begin = polygon_offsets(polygon);
        const long long end = polygon_offsets(polygon + 1);
        bool in_polygon = false;
        Real xj = static_cast<Real>(vertices(end - 1, 0));
        Real yj = static_cast<Real>(vertices(end - 1, 1));
        for (long long vertex = begin; vertex < end; ++vertex) {
            const Real xi = static_cast<Real>(vertices(vertex, 0));
            const Real yi = static_cast<Real>(vertices(vertex, 1));
            if ((yi > y1) != (yj > y1)
                && x1 < (xj - xi) * (y1 - yi) / ((yj - yi) + epsilon) + xi)
                in_polygon = !in_polygon;
            if (sweep == 1) {
                // the step x0 + t d meets the edge xj + u e
                const Real ex = xi - xj;
                const Real ey = yi - yj;
                const Real denominator = dx * ey - dy * ex;
                if (denominator != Real(0.0)) {
                    const Real wx = xj - x0;
                    const Real wy = yj - y0;
                    const Real t = (wx * ey - wy * ex) / denominator;
                    const Real u = (wx * dy - wy * dx) / denominator;
                    if (t > Real(0.0) && t <= Real(1.0) && u >= Real(0.0)
                        && u <= Real(1.0) && t < crossing)
                        crossing = t;
                }
            }
            xj = xi;
            yj = yi;
        }
        if (in_polygon) inside = true;
    }
    if (inverted == 1) inside = !inside;
    if (crossing <= Real(1.0)) return crossing;
    return inside ? Real(0.0) : Real(2.0);
}
