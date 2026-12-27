#include "adapt.hpp"
#include <algorithm>
#include <set>
#include <cmath>
#include <unordered_map>
#include <cstdint>

namespace optifem {
using namespace detail;
Grid::Grid(const Points &x, const Cells &c)
    : points(x.rows(), Point::Zero()), cells(c.rows(), Tet{-1, -1, -1, -1}), labels(c.rows()),
      width(c.cols()) {
    if (width != x.cols() + 1)
        throw std::invalid_argument("Refinement requires linear elements");
    for (int i = 0; i < x.rows(); ++i)
        points[i].head(x.cols()) = x.row(i).transpose();
    for (int i = 0; i < c.rows(); ++i)
        for (int j = 0; j < width; ++j)
            cells[i][j] = c(i, j);
}
std::pair<Points, Cells> Grid::arrays() const {
    Points x(points.size(), width - 1);
    Cells c(cells.size(), width);
    for (size_t i = 0; i < points.size(); ++i)
        x.row(i) = points[i].head(width - 1).transpose();
    for (size_t i = 0; i < cells.size(); ++i) {
        for (int j = 0; j < width; ++j)
            c(i, j) = cells[i][j];
        // Local cuts and cavity flips may emit either winding. Normalize
        // only at export, keeping the cell index, parent and material.
        if (determinant(cells[i]) < 0)
            std::swap(c(i, 1), c(i, 2));
    }
    return {std::move(x), std::move(c)};
}
double Grid::determinant(const Tet &c) const {
    Point normal = (points[c[1]] - points[c[0]]).cross(points[c[2]] - points[c[0]]);
    return width == 3 ? normal.z() : normal.dot(points[c[3]] - points[c[0]]);
}
double Grid::quality(const Tet &c) const {
    double sum = 0;
    for (int i = 0; i < width; ++i)
        for (int j = 0; j < i; ++j)
            sum += (points[c[i]] - points[c[j]]).squaredNorm();
    double det = std::abs(determinant(c));
    return (width == 3 ? 2 * std::sqrt(3.) * det : 12 * std::pow(det / 2, 2. / 3)) / sum;
}
std::pair<Edge, double> Grid::longest(const Tet &c) const {
    std::pair<double, Edge> best = {0, {-1, -1}};
    for (int i = 0; i < width; ++i)
        for (int j = 0; j < i; ++j) {
            std::pair<double, Edge> candidate = {(points[c[i]] - points[c[j]]).squaredNorm(),
                                                 std::minmax(c[i], c[j])};
            best = std::max(best, candidate);
        }
    return {best.second, std::sqrt(best.first)};
}
std::map<Edge, int> Grid::split(const std::vector<Edge> &marked) {
    std::map<Edge, int> mid;
    for (auto edge : marked)
        if (edge.first >= 0)
            mid.emplace(edge, 0);
    if (mid.size() > size_t(std::numeric_limits<int>::max()) - points.size())
        throw std::overflow_error("Too many nodes");
    for (auto &[edge, id] : mid) {
        id = points.size();
        Point p = 0.5 * (points[edge.first] + points[edge.second]);
        points.push_back(p);
    }
    // Apply each marked edge to its whole star. A total order (length,
    // then node IDs) gives the same triangulation on either side of a face.
    const int original = points.size() - mid.size();
    for (size_t t = 0; t < cells.size(); ++t) {
        while (true) {
            auto c = cells[t];
            std::pair<double, Edge> best = {-1, {-1, -1}};
            int left = -1, right = -1, node = -1;
            for (int i = 0; i < width; ++i)
                for (int j = 0; j < i; ++j) {
                    if (c[i] >= original || c[j] >= original)
                        continue;
                    Edge e = std::minmax(c[i], c[j]);
                    auto found = mid.find(e);
                    if (found == mid.end())
                        continue;
                    std::pair<double, Edge> candidate = {(points[e.first] - points[e.second]).squaredNorm(),
                                                         e};
                    if (candidate > best) {
                        best = candidate;
                        left = i;
                        right = j;
                        node = found->second;
                    }
                }
            if (node < 0)
                break;
            if (cells.size() >= max_cells)
                throw std::overflow_error("Too many tetrahedra");
            cells[t][left] = node;
            c[right] = node;
            cells.push_back(c);
            labels.push_back(labels[t]);
        }
    }
    return mid;
}

Vector Space::quality() const {
    // Straight tetrahedral enrichment leaves the geometric simplex unchanged.
    Grid g = cells_.cols() == 10 ? Grid(points_, cells_.leftCols(4)) : Grid(points_, cells_);
    Vector result(cells_.rows());
    for (int i = 0; i < result.size(); ++i)
        result[i] = g.quality(g.cells[i]);
    return result;
}

// Predict all prefix sizes without allocating any trial meshes. Each distinct
// cut contributes one child per incident simplex. In a tetrahedron only the
// edge opposite the first cut survives in both daughters. It contributes
// one extra child if marked. All remaining original edges share at least
// one endpoint with the first cut, and survive in just one daughter.
// Adding an earlier cut can remove at most one bonus, so sizes never fall.
int Space::refinement_prefix(const Eigen::VectorXi &ranked, int limit, int nodes) const {
    if (nodes < points_.rows() || limit < cells_.rows() || ranked.size() > cells_.rows())
        throw std::invalid_argument("Invalid refinement budget or selection size");
    Grid grid(points_, cells_);
    auto key = [](Edge e) {
        return (uint64_t(e.first) << 32) | uint32_t(e.second);
    };
    std::unordered_map<uint64_t, int> first;
    first.reserve(ranked.size());
    int prefix = ranked.size();
    for (int i = 0; i < ranked.size(); ++i) {
        if (ranked[i] < 0 || ranked[i] >= cells_.rows())
            throw std::invalid_argument("Invalid refinement index");
        // Each distinct midpoint is shared by the entire incident star.
        const auto edge = key(grid.longest(grid.cells[ranked[i]]).first);
        if (first.emplace(edge, i).second && first.size() > size_t(nodes - points_.rows())) {
            first.erase(edge);
            prefix = i;
            break;
        }
    }
    std::vector<int64_t> growth(prefix);
    struct Cut {
        int rank, mask;
        std::pair<double, Edge> priority;
    };
    for (const auto &cell : grid.cells) {
        Cut cuts[6];
        int n = 0;
        for (int i = 0; i < grid.width; ++i)
            for (int j = 0; j < i; ++j) {
                Edge e = std::minmax(cell[i], cell[j]);
                auto pos = first.find(key(e));
                if (pos == first.end())
                    continue;
                const auto delta = grid.points[e.first] - grid.points[e.second];
                cuts[n++] = {pos->second, (1 << i) | (1 << j), {delta.squaredNorm(), e}};
                ++growth[pos->second];
            }
        if (grid.width != 4 || n < 2)
            continue;
        // Visit the at most six edges in marking order, maintaining the
        // longest-edge priority (including the same ID tie-break as split).
        for (int i = 1; i < n; ++i)
            for (int j = i; j > 0 && cuts[j].rank < cuts[j - 1].rank; --j)
                std::swap(cuts[j], cuts[j - 1]);
        int best = 0, bonus = 0;
        for (int i = 1; i < n; ++i) {
            if (cuts[i].priority > cuts[best].priority)
                best = i;
            int extra = 0;
            for (int j = 0; j <= i; ++j)
                if ((cuts[j].mask & cuts[best].mask) == 0)
                    extra = 1;
            growth[cuts[i].rank] += extra - bonus;
            bonus = extra;
        }
    }
    int64_t total = cells_.rows();
    for (int i = 0; i < prefix; ++i) {
        total += growth[i];
        if (total > std::min(limit, cell_limit))
            return i;
    }
    return prefix;
}

Space Space::refine(const Eigen::VectorXi &marked) const {
    Grid g(points_, cells_);
    std::vector<Edge> edges;
    for (int i : marked) {
        if (i < 0 || i >= cells_.rows())
            throw std::invalid_argument("Invalid cell index");
        edges.push_back(g.longest(g.cells[i]).first);
    }
    for (int i = 0; i < cells_.rows(); ++i)
        g.labels[i] = i;
    auto mid = g.split(edges);
    auto [x, c] = g.arrays();
    Space child(std::move(x), std::move(c));
    child.names_ = names_;
    child.parents_ = Eigen::Map<Eigen::VectorXi>(g.labels.data(), g.labels.size());
    for (int i = 0; i < child.labels_.size(); ++i)
        child.labels_[i] = labels_[g.labels[i]];
    // Every new boundary node has exactly two original endpoints.
    std::vector<Edge> endpoints(mid.size());
    for (auto &[edge, node] : mid)
        endpoints[node - points_.rows()] = edge;
    std::map<std::set<int>, int> old;
    for (int i = 0; i < facets_.rows(); ++i) {
        std::set<int> key;
        for (int j = 0; j < facets_.cols(); ++j)
            key.insert(facets_(i, j));
        old[key] = i;
    }
    child.face_parents_.resize(child.facets_.rows());
    for (int i = 0; i < child.facets_.rows(); ++i) {
        std::set<int> key;
        for (int j = 0; j < facets_.cols(); ++j) {
            int node = child.facets_(i, j);
            if (node < points_.rows())
                key.insert(node);
            else {
                auto edge = endpoints[node - points_.rows()];
                key.insert(edge.first);
                key.insert(edge.second);
            }
        }
        child.face_parents_[i] = old.at(key);
    }
    return child;
}
Space Space::optimized(int passes) const {
    Grid g(points_, cells_);
    g.labels.assign(labels_.data(), labels_.data() + labels_.size());
    g.optimize(passes);
    auto [x, c] = g.arrays();
    Space result(std::move(x), std::move(c));
    result.names_ = names_;
    result.labels_ = Eigen::Map<Eigen::VectorXi>(g.labels.data(), g.labels.size());
    return result;
}
} // namespace optifem
