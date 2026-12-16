#pragma once
#include "optifem.hpp"
#include <Eigen/Geometry>
#include <limits>
#include <map>
#include <future>
#include <stdexcept>

namespace optifem::detail {
using Point = Eigen::Vector3d;
using Tet = std::array<int, 4>;
using Edge = std::pair<int, int>;
using Face = std::array<int, 3>;
constexpr int cell_limit = std::numeric_limits<int>::max() / 16;

std::pair<Sparse, Sparse> mode_operators(const Cells &nodes, const Points &mass, const Points &stiffness,
                                         const std::vector<int> &interior, int size, const Vector &index,
                                         double shift, double scale, int workers);

// Each job writes a disjoint range. Join all workers before destroying inputs,
// including when a worker throws. Topology changes are always serial.
template <class Work> void parallel(int count, int workers, Work work, int grain = 512) {
    if (workers < 1 || workers > 64)
        throw std::invalid_argument("workers must be between 1 and 64");
    workers = std::min(workers, std::max(1, count / grain));
    std::vector<std::future<void>> tasks;
    auto run = [&](int w) {
        for (int i = int(int64_t(count) * w / workers); i < int64_t(count) * (w + 1) / workers; ++i)
            work(i);
    };
    for (int w = 1; w < workers; ++w)
        tasks.push_back(std::async(std::launch::async, run, w));
    run(0);
    for (auto &task : tasks)
        task.get();
}

// Mutable scratch storage is local to one build. A Space owns its finalized
// arrays, so an exception cannot invalidate the source or any NumPy views.
struct Grid {
    std::vector<Point> points;
    std::vector<Tet> cells;
    std::vector<int> labels;
    int width;
    size_t max_cells = cell_limit;
    Grid(const Points &x, const Cells &c);
    std::pair<Points, Cells> arrays() const;
    double determinant(const Tet &c) const;
    double quality(const Tet &c) const;
    std::pair<Edge, double> longest(const Tet &c) const;
    std::map<Edge, int> split(const std::vector<Edge> &marked);
    void optimize(int passes);
};
} // namespace optifem::detail
