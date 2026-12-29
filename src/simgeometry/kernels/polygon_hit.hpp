// The swept hit test of polygon objects for the C++ kernels of any package:
//
//     #include "simgeometry/kernels/polygon_hit.hpp"
//
//     const simgeometry_polygons::Polygons polygons(vertices, offsets, num_polygons);
//     const double t = polygons.hit_time(first, last, inverted, x0, y0, x1, y1, sweep);
//
// with include_dirs=(*xp.kernels.source_roots("simgeometry"), xp.cuda.cuda_include_dir()), the last
// for the array views. The test of one polygon is simgeometry_object_hit_time of polygon_hit.cuh,
// compiled as C++: one definition for both. The polygons that a step does not reach are left out
// by their bounding boxes, as in polygon_hit_pyccel.py, which changes no result.

#ifndef SIMGEOMETRY_KERNELS_POLYGON_HIT_HPP
#define SIMGEOMETRY_KERNELS_POLYGON_HIT_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

// a C++ compiler has no device functions
#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#include "simgeometry/kernels/polygon_hit.cuh"

namespace simgeometry_polygons {

// Polygon p has the vertices offsets[p] <= v < offsets[p + 1] of the (V, 2) `vertices`, with the
// closing edge implied. The arrays are the caller's and must outlive this.
struct Polygons {
    Array2D<double> vertices;
    Array1D<long long> offsets;
    std::vector<double> boxes;  // low x, high x, low y, high y of each polygon

    Polygons(double* points, std::int64_t* starts, std::int64_t num_polygons)
        : vertices{points, {0, 2}, {2, 1}},
          offsets{reinterpret_cast<long long*>(starts), {num_polygons + 1}, {1}},
          boxes(static_cast<std::size_t>(4 * std::max<std::int64_t>(num_polygons, 0))) {
        static_assert(sizeof(long long) == sizeof(std::int64_t), "polygon_hit.cuh has long long");
        if (num_polygons > 0) vertices.shape[0] = starts[num_polygons];
        for (std::int64_t p = 0; p < num_polygons; ++p)
            for (int a = 0; a < 2; ++a) {
                double low = INFINITY, high = -INFINITY;
                for (std::int64_t v = starts[p]; v < starts[p + 1]; ++v) {
                    low = std::min(low, points[2 * v + a]);
                    high = std::max(high, points[2 * v + a]);
                }
                boxes[4 * p + 2 * a] = low;
                boxes[4 * p + 2 * a + 1] = high;
            }
    }

    // Where along the step from (x0, y0) to (x1, y1) the marker enters the object made of the
    // polygons first <= p < last: the parameter in (0, 1] of the first crossing (sweep 1), else 0
    // if the step ends in the solid, else 2. An inverted object is solid outside its polygons.
    double hit_time(std::int64_t first, std::int64_t last, bool inverted, double x0, double y0,
                    double x1, double y1, int sweep) const {
        double crossing = 2.0;
        bool inside = false;
        for (std::int64_t p = first; p < last; ++p) {
            const double* b = boxes.data() + 4 * p;
            if ((x0 < b[0] && x1 < b[0]) || (x0 > b[1] && x1 > b[1]) ||
                (y0 < b[2] && y1 < b[2]) || (y0 > b[3] && y1 > b[3]))
                continue;
            const double t = simgeometry_object_hit_time<double>(vertices, offsets, p, p + 1, 0,
                                                                 x0, y0, x1, y1, sweep);
            if (t == 0.0)
                inside = true;
            else
                crossing = std::min(crossing, t);
        }
        if (crossing <= 1.0) return crossing;
        return inside != inverted ? 0.0 : 2.0;
    }
};

}  // namespace simgeometry_polygons

#endif  // SIMGEOMETRY_KERNELS_POLYGON_HIT_HPP
