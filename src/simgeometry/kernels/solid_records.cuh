// The membership test of simple 3D solids on the GPU, for kernels of other packages that
// test points inside their own loops (#include "simgeometry/kernels/solid_records.cuh",
// with simgeometry's source root among the include directories). The records come from
// solid_records of simgeometry/solid_records.py, which describes the columns and holds the
// NumPy version of the test (containing_record).
#pragma once
#include "cunumpy/array_view.cuh"

// The first of the records 0 <= row < count that contains the point (x, y, z), or -1.
//
// Templated on the type Real of the records and the point: a float instance has no double
// arithmetic.
template <typename Real>
__device__ inline long long simgeometry_containing_record(
    const Array2D<Real>& records, long long count, Real x, Real y, Real z) {
    for (long long row = 0; row < count; ++row) {
        const Real dx = x - records(row, 2);
        const Real dy = y - records(row, 3);
        const Real dz = z - records(row, 4);
        const Real a0 = records(row, 5), a1 = records(row, 6), a2 = records(row, 7);
        bool inside;
        if (records(row, 0) == Real(0.0)) {  // a box
            inside = fabs(dx) <= a0 && fabs(dy) <= a1 && fabs(dz) <= a2;
        } else {
            // the coordinate along the axis (0 for a sphere, whose axis is zero) and the
            // squared distance from it
            const Real s = dx * a0 + dy * a1 + dz * a2;
            const Real c0 = dx - s * a0, c1 = dy - s * a1, c2 = dz - s * a2;
            const Real rho2 = c0 * c0 + c1 * c1 + c2 * c2;
            const Real inner = records(row, 9);
            const Real outer = records(row, 10) + records(row, 11) * s;
            inside = fabs(s) <= records(row, 8) && rho2 >= inner * inner
                     && rho2 <= outer * outer;
        }
        if (inside != (records(row, 1) != Real(0.0))) return row;
    }
    return -1;
}
