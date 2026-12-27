#include "optifem.hpp"
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>

namespace optifem {
using Edge = std::pair<int, int>;
constexpr int max_index = std::numeric_limits<int>::max();

Space::Space(Points coordinates, Cells connectivity, int workers)
    : points_(std::move(coordinates)), cells_(std::move(connectivity)) {
    const auto dim = points_.cols(), width = cells_.cols(), n = cells_.rows();
    if ((dim != 2 && dim != 3) || (width != dim + 1 && width != (dim == 2 ? 6 : 10)) || !n)
        throw std::invalid_argument("Expected nonempty triangles, quadratic triangles or tetrahedra");
    if (points_.rows() > max_index || n > max_index / (width * width))
        throw std::overflow_error("Mesh exceeds sparse index capacity");
    if (!points_.allFinite())
        throw std::invalid_argument("Nonfinite point");
    std::vector<bool> used(points_.rows());
    for (Eigen::Index i = 0; i < cells_.size(); ++i) {
        const auto node = cells_.data()[i];
        if (node < 0 || node >= points_.rows())
            throw std::invalid_argument("Invalid cell node index");
        used[node] = true;
    }
    if (std::find(used.begin(), used.end(), false) != used.end())
        throw std::invalid_argument("Every point must belong to a cell");
    // Release temporary face incidence before allocating the two dense
    // element caches on large linear tetrahedral meshes.
    const bool linear_tets = dim == 3 && width == 4;
    if (linear_tets)
        build_boundary();
    labels_.setZero(n);
    measures_.resize(n);
    stiffness_.resize(n, width * (width + 1) / 2);
    mass_.resize(n, width * (width + 1) / 2);
    if (width == 6)
        quadratic_elements(workers);
    else
        affine_elements(workers);
    if (!linear_tets)
        build_boundary();
}

Space::Space(Points coordinates, Cells connectivity, Eigen::VectorXi labels, std::vector<std::string> names)
    : Space(std::move(coordinates), std::move(connectivity)) {
    if (labels.size() != cells_.rows() || names.empty() || labels.minCoeff() < 0 ||
        size_t(labels.maxCoeff()) >= names.size() ||
        std::set<std::string>(names.begin(), names.end()).size() != names.size())
        throw std::invalid_argument("Invalid material labels");
    labels_ = std::move(labels);
    names_ = std::move(names);
}

void Space::build_boundary() {
    // Sorted keys keep face coefficients in lexicographic node order.
    struct Face {
        int count = 0;
        int side = 0;
        int mid = -1;
    };
    std::map<std::array<int, 3>, Face> faces;
    std::set<int> midpoints;
    const int dim = points_.cols();
    const bool tetra10 = dim == 3 && order() == 2;
    std::map<Edge, int> edge_nodes;
    int exterior = 0;
    // Bucket each linear tetrahedral face by its least vertex. Three
    // faces start at the least vertex of the cell and one at the second.
    // The compact buckets keep both owners until the manifold check.
    const bool compact = dim == 3 && !tetra10;
    std::vector<int> offsets;
    std::vector<std::array<int, 3>> records;
    if (compact) {
        offsets.resize(points_.rows() + 1);
        for (int t = 0; t < cells_.rows(); ++t) {
            int a = cells_(t, 0), b = cells_(t, 1);
            if (a > b)
                std::swap(a, b);
            for (int i = 2; i < 4; ++i) {
                int v = cells_(t, i);
                if (v < b) {
                    b = std::max(a, v);
                    a = std::min(a, v);
                }
            }
            offsets[a] += 3;
            ++offsets[b];
        }
        int start = 0;
        for (auto &entry : offsets) {
            const int count = entry;
            entry = start;
            start += count;
        }
        records.resize(start);
    }
    for (Eigen::Index t = 0; t < cells_.rows(); ++t) {
        if (tetra10) {
            for (int i = 0; i < 6; ++i) {
                const int a = cells_(t, simplex_edges[i][0]), b = cells_(t, simplex_edges[i][1]),
                          mid = cells_(t, i + 4);
                auto [it, inserted] = edge_nodes.emplace(std::minmax(a, b), mid);
                if (it->second != mid || (inserted && !midpoints.insert(mid).second))
                    throw std::invalid_argument("Inconsistent tetrahedral edge connectivity");
                const auto expected = (points_.row(a) + points_.row(b)) * 0.5;
                const double scale = (points_.row(a) - points_.row(b)).norm();
                if ((points_.row(mid) - expected).norm() > 1e-11 * scale)
                    throw std::invalid_argument(
                        "Quadratic tetrahedra require straight edges with midpoint nodes");
            }
        }
        // Transport the corner orientation to a canonical sorted facet.
        // Reversing a cell's local numbering leaves this side unchanged.
        const auto origin = points_.row(cells_(t, 0));
        const auto a = points_.row(cells_(t, 1)) - origin;
        const auto b = points_.row(cells_(t, 2)) - origin;
        double det = a[0] * b[1] - a[1] * b[0];
        if (dim == 3) {
            const Eigen::Vector3d u = a.transpose(), v = b.transpose();
            const Eigen::Vector3d w = (points_.row(cells_(t, 3)) - origin).transpose();
            det = u.dot(v.cross(w));
        }
        for (int i = 0; i <= dim; ++i) {
            std::array<int, 3> key = {-1, -1, -1};
            for (int j = 0; j < dim; ++j)
                key[j] = cells_(t, (i + j) % (dim + 1));
            // The cyclic shift contributes (-1)^(i*dim). Count inversions
            // while sorting so the second owner must have opposite side.
            int side = ((det < 0) != ((i * dim) % 2 != 0)) ? -1 : 1;
            for (int j = 1; j < dim; ++j)
                for (int k = j; k > 0 && key[k] < key[k - 1]; --k) {
                    std::swap(key[k], key[k - 1]);
                    side = -side;
                }
            if (compact) {
                records[offsets[key[0]]++] = {key[1], key[2], side * (int(t) + 1)};
                continue;
            }
            auto &face = faces[key];
            if (face.count == 1 && face.side == side)
                throw std::invalid_argument("Duplicate or overlapping cell " + std::to_string(t) +
                                            " across facet starting at node " + std::to_string(key[0]));
            face.side = side;
            if (++face.count > 2)
                throw std::invalid_argument("A facet belongs to more than two cells");
            exterior += face.count == 1 ? 1 : -1;
            if (dim == 2 && order() == 2) {
                const int mid = cells_(t, i + 3);
                if (face.count == 1 && !midpoints.insert(mid).second)
                    throw std::invalid_argument("Each edge needs its own midpoint");
                if (face.count == 2 && mid != face.mid)
                    throw std::invalid_argument("Inconsistent quadratic edge connectivity");
                face.mid = mid;
            }
        }
    }
    if (compact) {
        int begin = 0;
        for (int a = 0; a < points_.rows(); ++a) {
            const int end = offsets[a];
            std::sort(records.begin() + begin, records.begin() + end);
            while (begin < end) {
                const auto &r = records[begin++];
                auto same = [&]() {
                    return begin < end && records[begin][0] == r[0] && records[begin][1] == r[1];
                };
                if (!same()) {
                    faces.emplace_hint(faces.end(), std::array<int, 3>{a, r[0], r[1]}, Face{1, 0, -1});
                    ++exterior;
                    continue;
                }
                const int next = records[begin++][2];
                if (same())
                    throw std::invalid_argument("A facet belongs to more than two cells");
                if ((next < 0) == (r[2] < 0))
                    throw std::invalid_argument("Duplicate or overlapping cell " +
                        std::to_string(std::max(std::abs(next), std::abs(r[2])) - 1) +
                        " across facet starting at node " + std::to_string(a));
            }
        }
    }
    const int width = tetra10 ? 6 : (order() == 2 ? 3 : dim);
    if (exterior > max_index / (width * width))
        throw std::overflow_error("Boundary exceeds sparse index capacity");
    facets_.resize(exterior, width);
    boundary_measures_.resize(exterior);
    boundary_mass_.setZero(exterior, width * width);
    int f = 0;
    for (const auto &[key, face] : faces) {
        if (order() == 2 &&
            (midpoints.count(key[0]) || midpoints.count(key[1]) || (tetra10 && midpoints.count(key[2]))))
            throw std::invalid_argument("An edge midpoint cannot be a vertex");
        if (face.count != 1)
            continue;
        for (int j = 0; j < dim; ++j)
            facets_(f, j) = key[j];
        const auto delta = points_.row(key[1]) - points_.row(key[0]);
        if (tetra10) {
            const Eigen::Vector3d a = delta.transpose(),
                                  b = (points_.row(key[2]) - points_.row(key[0])).transpose();
            boundary_measures_[f] = a.cross(b).norm() / 2;
            for (int i = 0; i < 3; ++i)
                facets_(f, 3 + i) = edge_nodes.at(std::minmax(key[i], key[(i + 1) % 3]));
            // Exact P2 face mass for vertices 0,1,2 and edges 01,12,20.
            constexpr int weights[6][6] = {{6, -1, -1, 0, -4, 0},  {-1, 6, -1, 0, 0, -4},
                                           {-1, -1, 6, -4, 0, 0},  {0, 0, -4, 32, 16, 16},
                                           {-4, 0, 0, 16, 32, 16}, {0, -4, 0, 16, 16, 32}};
            for (int i = 0; i < 6; ++i)
                for (int j = 0; j < 6; ++j)
                    boundary_mass_(f, 6 * i + j) = boundary_measures_[f] * weights[i][j] / 180.;
        } else if (order() == 2) {
            facets_(f, 2) = face.mid;
            // Six-point Gauss-Legendre on the curved edge, parameterized on [-1,1].
            constexpr double t[] = {0.2386191860831969, 0.6612093864662645, 0.9324695142031521};
            constexpr double w[] = {0.4679139345726910, 0.3607615730481386, 0.1713244923791704};
            const auto offset = points_.row(face.mid) - points_.row(key[0]);
            boundary_measures_[f] = 0;
            for (int i = 0; i < 3; ++i)
                for (double u : {-t[i], t[i]}) {
                    const double basis[] = {u * (u - 1) / 2, u * (u + 1) / 2, 1 - u * u};
                    const double weight = w[i] * ((u + 0.5) * delta - 2 * u * offset).norm();
                    boundary_measures_[f] += weight;
                    for (int a = 0; a < 3; ++a)
                        for (int b = 0; b < 3; ++b)
                            boundary_mass_(f, 3 * a + b) += weight * basis[a] * basis[b];
                }
        } else {
            if (dim == 2)
                boundary_measures_[f] = delta.norm();
            else {
                const Eigen::Vector3d a = delta.transpose();
                const Eigen::Vector3d b = (points_.row(key[2]) - points_.row(key[0])).transpose();
                boundary_measures_[f] = a.cross(b).norm() / 2;
            }
            for (int a = 0; a < width; ++a)
                for (int b = 0; b < width; ++b)
                    boundary_mass_(f, width * a + b) =
                        boundary_measures_[f] * (1 + (a == b)) / (width * (width + 1));
        }
        ++f;
    }
}

Space Space::quadratic(const std::vector<double> &radii) const {
    const int corners = points_.cols() + 1, edge_count = corners == 4 ? 6 : 3;
    if (order() != 1 || (corners == 4 && !radii.empty()))
        throw std::invalid_argument("Use linear simplices and specify circular radii only for triangles");
    for (double r : radii)
        if (!(r > 0) || !std::isfinite(r))
            throw std::invalid_argument("Invalid radius");
    std::map<Edge, int> edges;
    auto edge = [&](int t, int i) -> Edge {
        int a = cells_(t, simplex_edges[i][0]), b = cells_(t, simplex_edges[i][1]);
        return {std::min(a, b), std::max(a, b)};
    };
    for (int t = 0; t < cells_.rows(); ++t)
        for (int i = 0; i < edge_count; ++i)
            edges.emplace(edge(t, i), 0);
    if (edges.size() > static_cast<size_t>(max_index - points_.rows()))
        throw std::overflow_error("Too many edge nodes");
    Points points(points_.rows() + edges.size(), points_.cols());
    points.topRows(points_.rows()) = points_;
    int next = points_.rows();
    for (auto &[pair, id] : edges) {
        id = next++;
        const auto a = points_.row(pair.first), b = points_.row(pair.second);
        points.row(id) = (a + b) / 2;
        for (double r : radii) {
            if (std::abs(a.norm() - r) > 1e-12 * r || std::abs(b.norm() - r) > 1e-12 * r)
                continue;
            const double length = points.row(id).norm();
            if (!length)
                throw std::invalid_argument("Cannot fit diameter to circular edge");
            points.row(id) *= r / length;
        }
    }
    Cells cells(cells_.rows(), corners + edge_count);
    cells.leftCols(corners) = cells_;
    for (int t = 0; t < cells.rows(); ++t)
        for (int i = 0; i < edge_count; ++i)
            cells(t, i + corners) = edges.at(edge(t, i));
    return Space(std::move(points), std::move(cells), labels_, names_);
}

Space Space::box(const std::array<double, 3> &size, const std::array<int, 3> &shape) {
    for (double length : size)
        if (!(length > 0) || !std::isfinite(length))
            throw std::invalid_argument("Invalid box");
    auto [points, cells] = lattice(shape);
    // Lexicographic axis permutations 021, 102 and 210 are odd.
    for (Eigen::Index i = 0; i < cells.rows(); i += 6)
        for (int offset : {1, 2, 5})
            std::swap(cells(i + offset, 1), cells(i + offset, 2));
    for (int a = 0; a < 3; ++a) {
        const double step = size[a] / (shape[a] - 1);
        for (int i = 0; i < points.rows(); ++i)
            points(i, a) = points(i, a) == shape[a] - 1 ? size[a] : points(i, a) * step;
    }
    return Space(std::move(points), std::move(cells));
}

std::pair<Points, Cells> Space::lattice(const std::array<int, 3> &shape) {
    int nodes = 1, elements = 6;
    for (int axis = 0; axis < 3; ++axis) {
        const int n = shape[axis];
        if (n < 2)
            throw std::invalid_argument("Invalid box");
        if (nodes > max_index / n || elements > max_index / 16 / (n - 1))
            throw std::overflow_error("Box too large");
        nodes *= n;
        elements *= n - 1;
    }
    Points points(nodes, 3);
    Cells cells(elements, 4);
    int p = 0, t = 0;
    const int stride[] = {shape[1] * shape[2], shape[2], 1};
    for (int i = 0; i < shape[0]; ++i)
        for (int j = 0; j < shape[1]; ++j)
            for (int k = 0; k < shape[2]; ++k, ++p) {
                const int coords[] = {i, j, k};
                bool last = false;
                for (int a = 0; a < 3; ++a) {
                    const bool end = coords[a] == shape[a] - 1;
                    points(p, a) = coords[a];
                    last |= end;
                }
                if (last)
                    continue;
                std::array<int, 3> order = {0, 1, 2};
                do {
                    cells(t, 0) = p;
                    for (int a = 0; a < 3; ++a)
                        cells(t, a + 1) = cells(t, a) + stride[order[a]];
                    ++t;
                } while (std::next_permutation(order.begin(), order.end()));
            }
    return {std::move(points), std::move(cells)};
}

Space Space::fiber(double core, double outer, int resolution, int order) {
    if (!(core > 0 && outer > core) || !std::isfinite(outer) || resolution < 2 || (order != 1 && order != 2))
        throw std::invalid_argument("Invalid fiber mesh parameters");
    const double ratio = std::log(outer / core);
    const double layers = std::ceil(ratio * resolution);
    const double vertices = 1 + 4.0 * resolution * (resolution + 1.0) + 8.0 * resolution * layers;
    if (vertices > max_index / (order == 2 ? 72 : 18))
        throw std::overflow_error("Fiber mesh too large");
    const int total = static_cast<int>(vertices);
    Points points(total, 2);
    Cells cells(2 * (total - 1) - 8 * resolution, 3);
    points.row(0).setZero();
    int start = 1, t = 0, previous = 0;
    const double tau = 2 * std::acos(-1.0);
    for (int ring = 1; ring <= resolution + layers; ++ring) {
        const int n = 8 * std::min(ring, resolution);
        const double radius =
            ring <= resolution
                ? core * ring / resolution
                : (ring == resolution + layers ? outer
                                               : core * std::exp(ratio * (ring - resolution) / layers));
        const double phase = (ring % 2) * 0.5;
        for (int j = 0; j < n; ++j) {
            const double angle = tau * (j + phase) / n;
            points.row(start + j) << radius * std::cos(angle), radius * std::sin(angle);
        }
        if (ring == 1) {
            for (int j = 0; j < n; ++j)
                cells.row(t++) << 0, start + j, start + (j + 1) % n;
        } else {
            // Merge the angularly ordered edges of adjacent rings. Every annulus
            // has its own triangles, so no triangle crosses the core interface.
            int i = 0, j = 0;
            while (i < previous || j < n) {
                const int a = start - previous + i % previous, b = start + j % n;
                if (j < n && (i == previous || (j + phase + 0.5) * previous < (i + 1 - phase) * n)) {
                    cells.row(t++) << a, b, start + (j + 1) % n;
                    ++j;
                } else {
                    cells.row(t++) << a, b, start - previous + (i + 1) % previous;
                    ++i;
                }
            }
        }
        start += n;
        previous = n;
    }
    Space mesh(std::move(points), std::move(cells));
    if (order == 2)
        return mesh.quadratic({core, outer});
    return mesh;
}
} // namespace optifem
