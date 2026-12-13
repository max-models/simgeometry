// The segment–triangle test on the GPU: the same arithmetic as
// triangle_fractions of triangle_hits.py and _triangle_fraction of
// mesh_first_hits_pyccel.py (Möller–Trumbore). Included by
// mesh_first_hits_cuda.cu and mesh_inside_cuda.cu, and by kernels of other
// packages that fuse the test into their own loops
// (#include "simgeometry/kernels/triangle_hit.cuh", with simgeometry's source
// root among the include directories).
#pragma once
#include "cunumpy/array_view.cuh"

// Where along the segment a + t d the triangle `face` of the (V, 3) vertices is
// met: the fraction t, or 2 when the line misses the triangle. The barycentric
// coordinates are not returned. A segment in the triangle's plane never meets
// it; edges and vertices belong to the triangle.
__device__ inline double simgeometry_triangle_fraction(
    Array2D<double> vertices, Array2D<long long> faces, long long face,
    double ax, double ay, double az, double dx, double dy, double dz) {
    const long long v0 = faces(face, 0);
    const long long v1 = faces(face, 1);
    const long long v2 = faces(face, 2);
    const double e1x = vertices(v1, 0) - vertices(v0, 0);
    const double e1y = vertices(v1, 1) - vertices(v0, 1);
    const double e1z = vertices(v1, 2) - vertices(v0, 2);
    const double e2x = vertices(v2, 0) - vertices(v0, 0);
    const double e2y = vertices(v2, 1) - vertices(v0, 1);
    const double e2z = vertices(v2, 2) - vertices(v0, 2);
    const double px = dy * e2z - dz * e2y;
    const double py = dz * e2x - dx * e2z;
    const double pz = dx * e2y - dy * e2x;
    const double det = e1x * px + e1y * py + e1z * pz;
    if (det == 0.0) return 2.0;
    const double inv = 1.0 / det;
    const double sx = ax - vertices(v0, 0);
    const double sy = ay - vertices(v0, 1);
    const double sz = az - vertices(v0, 2);
    const double u = (sx * px + sy * py + sz * pz) * inv;
    if (u < 0.0 || u > 1.0) return 2.0;
    const double qx = sy * e1z - sz * e1y;
    const double qy = sz * e1x - sx * e1z;
    const double qz = sx * e1y - sy * e1x;
    const double v = (dx * qx + dy * qy + dz * qz) * inv;
    if (v < 0.0 || u + v > 1.0) return 2.0;
    return (e2x * qx + e2y * qy + e2z * qz) * inv;
}
