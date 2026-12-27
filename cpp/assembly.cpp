#include "adapt.hpp"
#include <Eigen/Geometry>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace optifem {
using Vec = std::array<double, 3>;
static Vec cross(const Vec &a, const Vec &b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

static double dot(const Vec &a, const Vec &b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// Integrate only the cells and faces incident to a moved quadratic edge.
// The tensor Gauss rule includes the Duffy Jacobian. Five points per
// direction cover degree 4 (mass) + 3 (determinant) + 2 (Duffy).
Space Space::curved(const Eigen::VectorXi &indices, const Points &positions, int workers) const {
    if (cells_.cols() != 10 || indices.size() != positions.rows() || positions.cols() != 3 ||
        !positions.allFinite())
        throw std::invalid_argument("Expected tetrahedral edge coordinates");
    Space result(*this);
    std::vector<char> moved(points_.rows());
    for (int t = 0; t < cells_.rows(); ++t)
        for (int i = 4; i < 10; ++i)
            moved[cells_(t, i)] = 1;
    for (int i = 0; i < indices.size(); ++i) {
        const int node = indices[i];
        if (node < 0 || node >= points_.rows() || moved[node] != 1)
            throw std::invalid_argument("Expected distinct edge nodes");
        moved[node] = 2;
        result.points_.row(node) = positions.row(i);
    }
    constexpr double x[] = {.046910077030668, .2307653449471585, .5, .7692346550528415, .953089922969332};
    constexpr double w[] = {.1184634425280945, .2393143352496832, .2844444444444444, .2393143352496832,
                            .1184634425280945};
    auto integrate = [&](int t, bool face) {
        const auto &nodes = face ? facets_ : cells_;
        const int corners = face ? 3 : 4, width = face ? 6 : 10;
        bool affected = false;
        for (int i = corners; i < width; ++i)
            affected |= moved[nodes(t, i)] == 2;
        if (!affected)
            return;
        Eigen::Matrix<double, 3, 10> coords = Eigen::Matrix<double, 3, 10>::Zero();
        for (int i = 1; i < width; ++i)
            coords.col(i) = (result.points_.row(nodes(t, i)) - result.points_.row(nodes(t, 0))).transpose();
        const double reference =
            face ? coords.col(1).cross(coords.col(2)).norm() : coords.middleCols<3>(1).determinant();
        auto &measure = face ? result.boundary_measures_[t] : result.measures_[t];
        auto &mass = face ? result.boundary_mass_ : result.mass_;
        measure = 0;
        mass.row(t).setZero();
        if (!face)
            result.stiffness_.row(t).setZero();
        for (int a = 0; a < 5; ++a)
            for (int b = 0; b < 5; ++b)
                for (int c = 0; c < (face ? 1 : 5); ++c) {
                    double u = x[a], v = x[b] * (1 - u), z = face ? 0 : x[c] * (1 - u - v);
                    double weight = w[a] * w[b] * (1 - u) * (face ? 1 : w[c] * (1 - u - v));
                    const double l[] = {1 - u - v - z, u, v, z};
                    Eigen::Matrix<double, 10, 3> grads = Eigen::Matrix<double, 10, 3>::Zero();
                    const Eigen::Vector3d g[] = {{-1, -1, face ? 0. : -1.}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
                    double basis[10];
                    for (int i = 0; i < corners; ++i) {
                        basis[i] = l[i] * (2 * l[i] - 1);
                        grads.row(i) = (4 * l[i] - 1) * g[i].transpose();
                    }
                    for (int i = corners; i < width; ++i) {
                        const auto &pair = simplex_edges[i - corners];
                        int j = pair[0], k = pair[1];
                        basis[i] = 4 * l[j] * l[k];
                        grads.row(i) = 4 * (l[j] * g[k] + l[k] * g[j]).transpose();
                    }
                    const Eigen::Matrix3d jac = coords * grads;
                    const double det = face ? jac.col(0).cross(jac.col(1)).norm() : jac.determinant();
                    if (!(det / reference > 1e-10) || !std::isfinite(det))
                        throw std::invalid_argument("Folded or singular curved tetrahedron");
                    if (!face)
                        grads = grads * jac.inverse();
                    weight *= std::abs(det);
                    measure += weight;
                    for (int i = 0; i < width; ++i)
                        for (int j = 0; j < (face ? width : i + 1); ++j) {
                            mass(t, face ? i * width + j : packed(i, j)) += weight * basis[i] * basis[j];
                            if (!face)
                                result.stiffness_(t, packed(i, j)) += weight * grads.row(i).dot(grads.row(j));
                        }
                }
        if (!std::isfinite(measure) || !mass.row(t).allFinite() ||
            (!face && !result.stiffness_.row(t).allFinite()))
            throw std::overflow_error("Nonfinite curved form");
    };
    detail::parallel(cells_.rows(), workers, [&](int t) { integrate(t, false); }, 16);
    detail::parallel(facets_.rows(), workers, [&](int t) { integrate(t, true); }, 16);
    return result;
}

void Space::affine_elements(int workers) {
    const auto dim = points_.cols();
    const auto width = cells_.cols();
    const auto count = cells_.rows();
    const auto &nodes = cells_;
    const auto &x = points_;
    auto &volume = measures_;
    detail::parallel(count, workers, [&](int t) {
        // A unit normal completes the Jacobian for planar triangles.
        Vec edge[3] = {{}, {}, {0, 0, 1}};
        double scale = 0;
        for (int i = 0; i < dim; ++i) {
            for (int j = 0; j < dim; ++j) {
                edge[i][j] = x(nodes(t, i + 1), j) - x(nodes(t, 0), j);
                scale = std::max(scale, std::abs(edge[i][j]));
            }
        }
        Vec gradient[4] = {{}, cross(edge[1], edge[2]), cross(edge[2], edge[0]), cross(edge[0], edge[1])};
        const double determinant = dot(edge[0], gradient[1]);
        const double reference = scale * scale * (dim == 2 ? 1 : scale);
        if (!std::isfinite(determinant) ||
            std::abs(determinant) <= 64 * std::numeric_limits<double>::epsilon() * reference)
            throw std::invalid_argument("Degenerate geometry in cell " + std::to_string(t));
        volume(t) = std::abs(determinant) / (dim == 2 ? 2 : 6);
        for (int i = 1; i <= dim; ++i) {
            for (int j = 0; j < dim; ++j) {
                gradient[i][j] /= determinant;
                gradient[0][j] -= gradient[i][j];
            }
        }
        if (width == 10) {
            // Vertex functions are L_i(2L_i-1), edge functions 4L_i L_j.
            // Their gradient products are quadratic on an affine tetrahedron.
            // The four symmetric quadrature points integrate them exactly.
            constexpr double a = 0.5854101966249685, b = 0.1381966011250105;
            double local[10][10] = {};
            for (int q = 0; q < 4; ++q) {
                Vec derivatives[10];
                for (int d = 0; d < 3; ++d) {
                    for (int i = 0; i < 4; ++i)
                        derivatives[i][d] = (4 * (i == q ? a : b) - 1) * gradient[i][d];
                    for (int i = 0; i < 6; ++i) {
                        const int u = simplex_edges[i][0], v = simplex_edges[i][1];
                        derivatives[4 + i][d] =
                            4 * ((u == q ? a : b) * gradient[v][d] + (v == q ? a : b) * gradient[u][d]);
                    }
                }
                for (int i = 0; i < 10; ++i)
                    for (int j = 0; j <= i; ++j)
                        local[i][j] += dot(derivatives[i], derivatives[j]);
            }
            // Exact quartic mass integrals in units of V/420, classified
            // by the number of vertices shared by the two basis functions.
            for (int i = 0; i < 10; ++i)
                for (int j = 0; j <= i; ++j) {
                    int weight;
                    if (i < 4)
                        weight = i == j ? 6 : 1;
                    else {
                        const auto &e = simplex_edges[i - 4];
                        if (j < 4)
                            weight = (e[0] == j || e[1] == j) ? -4 : -6;
                        else {
                            const auto &f = simplex_edges[j - 4];
                            bool adjacent = e[0] == f[0] || e[0] == f[1] || e[1] == f[0] || e[1] == f[1];
                            weight = i == j ? 32 : (adjacent ? 16 : 8);
                        }
                    }
                    double entry = local[i][j] * volume[t] / 4;
                    if (!std::isfinite(entry))
                        throw std::overflow_error("Nonfinite quadratic stiffness");
                    stiffness_(t, packed(i, j)) = entry;
                    mass_(t, packed(i, j)) = volume[t] * weight / 420.;
                }
            return;
        }
        for (int i = 0; i < width; ++i) {
            for (int j = 0; j <= i; ++j) {
                const double entry = volume(t) * dot(gradient[i], gradient[j]);
                if (!std::isfinite(entry))
                    throw std::overflow_error("Nonfinite stiffness");
                stiffness_(t, packed(i, j)) = entry;
                mass_(t, packed(i, j)) = volume(t) * (1 + (i == j)) / (width * (width + 1));
            }
        }
    });
}

// Reference triangle ordering: vertices 0,1,2 then edges 01,12,20.
// Duffy mapping of a four-point Gauss rule in each coordinate integrates
// degree-six polynomials exactly, including the curved-element mass integrand.
struct QuadraturePoint {
    double weight;
    std::array<double, 6> basis, dr, ds;

    QuadraturePoint(double r, double s, double w) : weight(w) {
        const double a = 1 - r - s;
        basis = {a * (2 * a - 1), r * (2 * r - 1), s * (2 * s - 1), 4 * a * r, 4 * r * s, 4 * s * a};
        dr = {1 - 4 * a, 4 * r - 1, 0, 4 * (a - r), 4 * s, -4 * s};
        ds = {1 - 4 * a, 0, 4 * s - 1, -4 * r, 4 * r, 4 * (a - s)};
    }
};

// The P2 map has an affine derivative, hence its signed determinant is
// quadratic. Check its minimum on each edge and at any interior minimum.
// Normalize first so the safety margin scales with the element.
static bool valid_triangle(const double *x, const double *y, double orientation) {
    double scale = 0;
    for (int i = 1; i < 6; ++i)
        scale = std::max({scale, std::abs(x[i]), std::abs(y[i])});
    if (!(scale > 0) || !std::isfinite(scale) || !std::isfinite(orientation) || orientation == 0)
        return false;
    auto determinant = [&](double r, double s) {
        const QuadraturePoint q(r, s, 1);
        double xr = 0, xs = 0, yr = 0, ys = 0;
        for (int i = 1; i < 6; ++i) {
            xr += (x[i] / scale) * q.dr[i];
            xs += (x[i] / scale) * q.ds[i];
            yr += (y[i] / scale) * q.dr[i];
            ys += (y[i] / scale) * q.ds[i];
        }
        return (orientation > 0 ? 1 : -1) * (xr * ys - xs * yr);
    };
    constexpr double margin = 512 * std::numeric_limits<double>::epsilon();
    const double a = determinant(0, 0), b = determinant(1, 0), c = determinant(0, 1);
    if (std::min({a, b, c}) <= margin)
        return false;
    const double ab = determinant(.5, 0), ac = determinant(0, .5), bc = determinant(.5, .5);
    // Positive Bernstein coefficients suffice for the usual gently curved case.
    if (std::min({2 * ab - .5 * (a + b), 2 * ac - .5 * (a + c),
                  2 * bc - .5 * (b + c)}) > margin)
        return true;
    auto edge_min = [](double p, double mid, double q) {
        const double k = 2 * (p + q - 2 * mid), slope = q - p - k;
        return k > 0 && slope < 0 && -slope < 2 * k ? p - slope * slope / (4 * k)
                                                       : std::min(p, q);
    };
    if (std::min({edge_min(a, ab, b), edge_min(a, ac, c), edge_min(b, bc, c)}) <= margin)
        return false;
    const double rr = 4 * (a + b - 2 * ab), ss = 4 * (a + c - 2 * ac);
    const double rs = 4 * (bc - ab - ac + a);
    const double dr = b - a - rr / 2, ds = c - a - ss / 2;
    const double h = rr * ss - rs * rs;
    if (rr > 0 && h > 0) {
        const double r = (rs * ds - ss * dr) / h, s = (rs * dr - rr * ds) / h;
        if (r > 0 && s > 0 && r + s < 1)
            return determinant(r, s) > margin;
    }
    return true;
}

void Space::quadratic_elements(int workers) {
    const auto count = cells_.rows();
    const auto &nodes = cells_;
    const auto &x = points_;
    auto &area = measures_;
    constexpr double abscissa[] = {0.06943184420297371, 0.33000947820757187, 0.6699905217924281,
                                   0.9305681557970262};
    constexpr double weight[] = {0.17392742256872693, 0.32607257743127305, 0.32607257743127305,
                                 0.17392742256872693};
    std::vector<QuadraturePoint> samples;
    samples.reserve(16);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            samples.emplace_back(abscissa[i], (1 - abscissa[i]) * abscissa[j],
                                 weight[i] * weight[j] * (1 - abscissa[i]));

    detail::parallel(count, workers, [&](int t) {
        double px[6], py_coord[6];
        for (int i = 0; i < 6; ++i) {
            px[i] = x(nodes(t, i), 0) - x(nodes(t, 0), 0);
            py_coord[i] = x(nodes(t, i), 1) - x(nodes(t, 0), 1);
        }
        const double orientation = px[1] * py_coord[2] - px[2] * py_coord[1];
        if (!valid_triangle(px, py_coord, orientation))
            throw std::invalid_argument("Singular or folded quadratic triangle " + std::to_string(t));
        double local_k[6][6] = {}, local_m[6][6] = {};
        area(t) = 0;
        for (const auto &q : samples) {
            double xr = 0, xs = 0, yr = 0, ys = 0;
            for (int i = 1; i < 6; ++i) {
                xr += px[i] * q.dr[i];
                xs += px[i] * q.ds[i];
                yr += py_coord[i] * q.dr[i];
                ys += py_coord[i] * q.ds[i];
            }
            const double det = xr * ys - xs * yr;
            const double scale = std::max({std::abs(xr), std::abs(xs), std::abs(yr), std::abs(ys)});
            if (!std::isfinite(det) || orientation == 0 || (det > 0) != (orientation > 0) ||
                std::abs(det) <= 64 * std::numeric_limits<double>::epsilon() * scale * scale)
                throw std::invalid_argument("Singular or folded quadratic triangle " + std::to_string(t));
            const double measure = std::abs(det) * q.weight;
            area(t) += measure;
            double dx[6], dy[6];
            for (int i = 0; i < 6; ++i) {
                dx[i] = (ys * q.dr[i] - yr * q.ds[i]) / det;
                dy[i] = (xr * q.ds[i] - xs * q.dr[i]) / det;
                for (int j = 0; j <= i; ++j) {
                    local_k[i][j] += measure * (dx[i] * dx[j] + dy[i] * dy[j]);
                    local_m[i][j] += measure * q.basis[i] * q.basis[j];
                }
            }
        }
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j <= i; ++j) {
                if (!std::isfinite(local_k[i][j]) || !std::isfinite(local_m[i][j]))
                    throw std::overflow_error("Nonfinite quadratic matrix");
                stiffness_(t, packed(i, j)) = local_k[i][j];
                mass_(t, packed(i, j)) = local_m[i][j];
            }
        }
    });
}
// Locate samples using a conservative Bernstein control hull, then invert
// the isoparametric mapping. Quadratic fields use the same basis as assembly.
Matrix Space::sample_grid(const Vector &values, const Vector &x, const Vector &y, int workers) const {
    if (points_.cols() != 2 || values.size() != points_.rows() || !values.allFinite())
        throw std::invalid_argument("Expected one finite field value per 2D node");
    for (const Vector *axis : {&x, &y}) {
        if (!axis->size() || !axis->allFinite() || !std::is_sorted(axis->data(), axis->data() + axis->size()))
            throw std::invalid_argument("Grid axes must be nonempty and sorted");
    }
    if (x.size() > std::numeric_limits<Eigen::Index>::max() / 8 / y.size())
        throw std::overflow_error("Grid too large");
    Matrix result = Matrix::Constant(y.size(), x.size(), std::numeric_limits<double>::quiet_NaN());
    const int partitions = std::min<int>(workers, std::min<Eigen::Index>(64, x.size()));
    detail::parallel(
        partitions, workers,
        [&](int tile) {
            const Eigen::Index begin = tile * x.size() / partitions, end = (tile + 1) * x.size() / partitions;
            for (int t = 0; t < cells_.rows(); ++t) {
                Eigen::Vector2d p[6];
                for (int i = 0; i < cells_.cols(); ++i)
                    p[i] = points_.row(cells_(t, i)).transpose();
                auto low = p[0], high = p[0];
                for (int i = 0; i < cells_.cols(); ++i) {
                    Eigen::Vector2d control = p[i];
                    if (i >= 3)
                        control = 2 * p[i] - 0.5 * (p[i - 3] + p[(i - 2) % 3]);
                    low = low.cwiseMin(control);
                    high = high.cwiseMax(control);
                }
                const auto start_x = std::lower_bound(x.data(), x.data() + x.size(), low.x()) - x.data();
                const auto start_y = std::lower_bound(y.data(), y.data() + y.size(), low.y()) - y.data();
                const double tolerance = 1e-12 * (high - low).norm();
                for (Eigen::Index col = std::max<Eigen::Index>(begin, start_x);
                     col < end && x[col] <= high.x(); ++col) {
                    for (Eigen::Index row = start_y; row < y.size() && y[row] <= high.y(); ++row) {
                        if (std::isfinite(result(row, col)))
                            continue;
                        Eigen::Vector2d target(x[col], y[row]);
                        Eigen::Vector2d delta = target - p[0], dr = p[1] - p[0], ds = p[2] - p[0];
                        double r = 0, s = 0;
                        for (int step = 0; step < 12; ++step) {
                            const double det = dr.x() * ds.y() - ds.x() * dr.y();
                            if (det == 0)
                                break;
                            r += (ds.y() * delta.x() - ds.x() * delta.y()) / det;
                            s += (dr.x() * delta.y() - dr.y() * delta.x()) / det;
                            if (order() == 1) {
                                if (r >= -1e-12 && s >= -1e-12 && r + s <= 1 + 1e-12)
                                    result(row, col) = (1 - r - s) * values[cells_(t, 0)] +
                                                       r * values[cells_(t, 1)] + s * values[cells_(t, 2)];
                                break;
                            }
                            const QuadraturePoint basis(r, s, 1);
                            dr.setZero();
                            ds.setZero();
                            delta = target - p[0];
                            for (int i = 1; i < 6; ++i) {
                                delta -= basis.basis[i] * (p[i] - p[0]);
                                dr += basis.dr[i] * (p[i] - p[0]);
                                ds += basis.ds[i] * (p[i] - p[0]);
                            }
                            if (delta.norm() <= tolerance) {
                                if (r >= -1e-11 && s >= -1e-11 && r + s <= 1 + 1e-11) {
                                    double value = 0;
                                    for (int i = 0; i < 6; ++i)
                                        value += basis.basis[i] * values[cells_(t, i)];
                                    result(row, col) = value;
                                }
                                break;
                            }
                        }
                    }
                }
            }
        },
        1);
    return result;
}
} // namespace optifem
