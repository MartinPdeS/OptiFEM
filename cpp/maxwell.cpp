#include "maxwell.hpp"
#include <map>
#include <limits>
#include <stdexcept>
#include <cmath>

namespace optifem {
MaxwellPlan::MaxwellPlan(const Space &space, int order)
    : transverse(order == 1 ? 3 : 8), width(order == 1 ? 6 : 14) {
    const auto &cells = space.cells();
    const auto &nodes = space.points();
    constexpr auto limit = std::numeric_limits<int>::max();
    if ((order != 1 && order != 2) || nodes.cols() != 2 || cells.cols() != 3 || !cells.rows() ||
        cells.rows() >= limit / (width * width) || nodes.rows() >= limit)
        throw std::invalid_argument("Expected degree 1 or 2 on a supported triangular mesh");
    struct Edge {
        int count = 0, trace = -1, midpoint = -1;
    };
    std::map<std::pair<int, int>, Edge> edges;
    std::vector<int> vertex(nodes.rows(), -1);
    triangles.resize(cells.rows());
    for (int t = 0; t < cells.rows(); ++t) {
        auto &cell = triangles[t];
        cell.area = space.measures()[t];
        for (int i = 0; i < 3; ++i) {
            int a = cells(t, i), b = cells(t, (i + 1) % 3), c = cells(t, (i + 2) % 3);
            vertex[a] = 0;
            if (++edges[std::minmax(a, b)].count > 2)
                throw std::invalid_argument("Nonmanifold triangle edge");
            cell.sign[i] = a < b ? 1 : -1;
            Eigen::Vector2d normal(nodes(b, 1) - nodes(c, 1), nodes(c, 0) - nodes(b, 0));
            double determinant = normal.dot((nodes.row(a) - nodes.row(c)).transpose());
            cell.gradient[i] = normal / determinant;
        }
    }
    for (auto &[key, edge] : edges) {
        if (edge.count == 1) {
            vertex[key.first] = vertex[key.second] = -1;
        } else {
            edge.trace = size_;
            size_ += order;
            if (order == 2)
                edge.midpoint = size_++;
        }
    }
    for (int &number : vertex)
        if (number == 0)
            number = size_++;
    for (int t = 0; t < cells.rows(); ++t) {
        auto &local = triangles[t].dof;
        for (int i = 0; i < 3; ++i) {
            int a = cells(t, i), b = cells(t, (i + 1) % 3);
            const auto &edge = edges.at(std::minmax(a, b));
            local[i] = edge.trace;
            local[transverse + i] = vertex[a];
            if (order == 2) {
                local[3 + i] = edge.trace < 0 ? -1 : edge.trace + 1;
                local[11 + i] = edge.midpoint;
            }
        }
        if (order == 2) {
            local[6] = size_++;
            local[7] = size_++;
        }
    }
    if (!size_)
        throw std::invalid_argument("No interior Maxwell degrees of freedom");
    weights_.resize(order == 1 ? 3 : 6);
    for (int q = 0; q < weights_.size(); ++q) {
        double coordinate = order == 1 ? 1. / 6 : (q < 3 ? 0.445948490915965 : 0.091576213509771);
        weights_[q] = order == 1 ? 1. / 3 : (q < 3 ? 0.223381589678011 : 0.109951743655322);
        Eigen::Vector3d point = Eigen::Vector3d::Constant(coordinate);
        point[q % 3] = 1 - 2 * coordinate;
        points.push_back(point);
    }
}

MaxwellPlan::Basis MaxwellPlan::evaluate(const Triangle &cell, const Eigen::Vector3d &p, double k) const {
    Basis basis;
    std::array<Eigen::Vector2d, 3> g;
    for (int i = 0; i < 3; ++i)
        g[i] = cell.gradient[i] / k;
    auto cross = [](const Eigen::Vector2d &a, const Eigen::Vector2d &b) {
        return a.x() * b.y() - a.y() * b.x();
    };
    for (int i = 0; i < 3; ++i) {
        int j = (i + 1) % 3;
        Eigen::Vector2d w = cell.sign[i] * (p[i] * g[j] - p[j] * g[i]);
        double curl = 2 * cell.sign[i] * cross(g[i], g[j]);
        if (transverse == 3) {
            basis.mixed[i] = w;
            basis.curl[i] = curl;
            basis.scalar[i] = p[i];
            basis.mixed[3 + i] = -g[i];
        } else {
            // Endpoint-weighted Whitney traces and two independent cell bubbles.
            for (int n = 0; n < (i == 2 ? 2 : 3); ++n) {
                int factor = n == 2 ? (i + 2) % 3 : ((cell.sign[i] > 0) == (n == 0) ? i : j);
                basis.mixed[3 * n + i] = p[factor] * w;
                basis.curl[3 * n + i] = p[factor] * curl + cross(g[factor], w);
            }
            basis.scalar[i] = p[i] * (2 * p[i] - 1);
            basis.scalar[3 + i] = 4 * p[i] * p[j];
            basis.mixed[8 + i] = -(4 * p[i] - 1) * g[i];
            basis.mixed[11 + i] = -4 * (p[i] * g[j] + p[j] * g[i]);
        }
    }
    return basis;
}

void MaxwellPlan::validate(double k, const ComplexMatrix &mu) const {
    if (!std::isfinite(k) || k <= 0 || mu.rows() != static_cast<Eigen::Index>(triangles.size()) ||
        mu.cols() != 3 || !mu.allFinite() || (mu.array() == Complex(0)).any())
        throw std::invalid_argument("Invalid wavenumber or magnetic tensors");
}

std::pair<ComplexSparse, ComplexSparse> MaxwellPlan::assemble(double k, const ComplexMatrix &eps,
                                                              const ComplexMatrix &mu) const {
    validate(k, mu);
    if (eps.rows() != mu.rows() || eps.cols() != 3 || !eps.allFinite())
        throw std::invalid_argument("Expected finite cell permittivities");
    std::vector<Eigen::Triplet<Complex>> left, right;
    left.reserve(triangles.size() * transverse * transverse);
    right.reserve(triangles.size() * width * width);
    for (int t = 0; t < mu.rows(); ++t) {
        const auto &cell = triangles[t];
        Complex a[8][8]{}, b[14][14]{};
        for (int q = 0; q < weights_.size(); ++q) {
            auto basis = evaluate(cell, points[q], k);
            double w = weights_[q] * cell.area * k * k;
            for (int i = 0; i < width; ++i) {
                const auto &u = basis.mixed[i];
                for (int j = 0; j <= i; ++j) {
                    const auto &v = basis.mixed[j];
                    double x = u.x() * v.x(), y = u.y() * v.y();
                    if (i < transverse)
                        a[i][j] +=
                            w * (x * eps(t, 0) + y * eps(t, 1) - basis.curl[i] * basis.curl[j] / mu(t, 2));
                    b[i][j] += w * (x / mu(t, 1) + y / mu(t, 0));
                    if (j >= transverse)
                        b[i][j] -=
                            w * eps(t, 2) * basis.scalar[i - transverse] * basis.scalar[j - transverse];
                }
            }
        }
        // Coordinate stretching gives complex symmetric, not Hermitian, matrices.
        for (int i = 0; i < width; ++i)
            for (int j = 0; j < width; ++j) {
                int row = cell.dof[i], col = cell.dof[j];
                if (row < 0 || col < 0)
                    continue;
                int u = std::max(i, j), v = std::min(i, j);
                if (u < transverse)
                    left.emplace_back(row, col, a[u][v]);
                right.emplace_back(row, col, b[u][v]);
            }
    }
    ComplexSparse a(size_, size_), b(size_, size_);
    a.setFromTriplets(left.begin(), left.end());
    b.setFromTriplets(right.begin(), right.end());
    return {std::move(a), std::move(b)};
}

std::pair<ComplexMatrix, ComplexMatrix> MaxwellPlan::fields(double k, const ComplexMatrix &mu,
                                                            const ComplexVector &indices,
                                                            const ComplexMatrix &field) const {
    validate(k, mu);
    const auto rows = 3 * mu.rows() * (weights_.size() + 1);
    if (!indices.size() || field.rows() != size_ || field.cols() != indices.size() || !indices.allFinite() ||
        !field.allFinite() ||
        indices.size() >
            std::numeric_limits<Eigen::Index>::max() / rows / static_cast<Eigen::Index>(sizeof(Complex)))
        throw std::invalid_argument("Invalid mode coefficients");
    ComplexMatrix electric(rows, indices.size()), magnetic(rows, indices.size());
    const Complex imaginary(0, 1);
    for (int t = 0; t < mu.rows(); ++t) {
        const auto &cell = triangles[t];
        for (int q = 0; q <= weights_.size(); ++q) {
            Eigen::Vector3d point = Eigen::Vector3d::Constant(1. / 3);
            if (q)
                point = points[q - 1];
            auto basis = evaluate(cell, point, k);
            int row = 3 * (q * mu.rows() + t);
            for (Eigen::Index m = 0; m < indices.size(); ++m) {
                Complex x{}, y{}, z{}, dx{}, dy{}, curl{};
                for (int i = 0; i < width; ++i) {
                    if (cell.dof[i] < 0)
                        continue;
                    Complex value = field(cell.dof[i], m);
                    dx += basis.mixed[i].x() * value;
                    dy += basis.mixed[i].y() * value;
                    if (i < transverse) {
                        x = dx;
                        y = dy;
                        curl += basis.curl[i] * value;
                    } else
                        z += basis.scalar[i - transverse] * value;
                }
                electric(row, m) = x;
                electric(row + 1, m) = y;
                electric(row + 2, m) = imaginary * indices[m] * z;
                magnetic(row, m) = -indices[m] * dy / (376.730313412 * mu(t, 0));
                magnetic(row + 1, m) = indices[m] * dx / (376.730313412 * mu(t, 1));
                magnetic(row + 2, m) = -imaginary * curl / (376.730313412 * mu(t, 2));
            }
        }
    }
    return {std::move(electric), std::move(magnetic)};
}
} // namespace optifem
