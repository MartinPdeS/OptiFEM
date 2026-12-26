#include "maxwell.hpp"
#include "adapt.hpp"
#include <algorithm>
#include <Eigen/LU>
#include <map>
#include <set>
#include <limits>
#include <stdexcept>
#include <cmath>

namespace optifem {
// Inputs are owned by this call. Rows store one tetrahedron each.
std::pair<Points3C, Points3C> maxwell_elements(Points gradients, Points3C curl_weight,
                                              Points3C mass_weight, Points3C source,
                                              ComplexVector polarization, Points nodes,
                                              Vector weights, int order, int workers) {
    const auto count = gradients.rows();
    const int width = order == 1 ? 6 : 20;
    if ((order != 1 && order != 2) || gradients.cols() != 12 || curl_weight.rows() != count ||
        curl_weight.cols() != 3 || mass_weight.rows() != count || mass_weight.cols() != 3 ||
        nodes.cols() != 4 || !nodes.rows() || nodes.rows() != weights.size() ||
        polarization.size() != 3 || source.rows() != count || source.cols() != nodes.rows() ||
        count > std::numeric_limits<int>::max() / (width * width))
        throw std::invalid_argument("Invalid tetrahedral Maxwell integration arrays");
    Points3C matrix = Points3C::Zero(count, width * width);
    Points3C force = Points3C::Zero(count, width);
    // Global vertex ordering fixes the two tangential face moments, even
    // when adjacent tetrahedra have opposite signed determinants.
    constexpr int edges[6][2] = {{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};
    constexpr int faces[4][3] = {{0,1,2},{0,1,3},{0,2,3},{1,2,3}};
    detail::parallel(static_cast<int>(count), workers, [&](int t) {
        Eigen::Vector3d g[4], value[20], curl[20];
        for (int i = 0; i < 4; ++i)
            g[i] = gradients.row(t).segment<3>(3 * i).transpose();
        for (Eigen::Index q = 0; q < nodes.rows(); ++q) {
            for (int k = 0; k < 6; ++k) {
                const int a = edges[k][0], b = edges[k][1], i = order * k;
                value[i] = nodes(q, a) * g[b] - nodes(q, b) * g[a];
                curl[i] = 2 * g[a].cross(g[b]);
                if (order == 2) {
                    const double f = nodes(q, b) - nodes(q, a);
                    value[i + 1] = f * value[i];
                    curl[i + 1] = f * curl[i] + (g[b] - g[a]).cross(value[i]);
                }
            }
            if (order == 2) {
                for (int k = 0; k < 8; ++k) {
                    const auto &face = faces[k / 2];
                    const int a = face[k % 2], b = face[1 - k % 2], c = face[2];
                    const Eigen::Vector3d edge = nodes(q, b) * g[c] - nodes(q, c) * g[b];
                    value[12 + k] = nodes(q, a) * edge;
                    curl[12 + k] = 2 * nodes(q, a) * g[b].cross(g[c]) + g[a].cross(edge);
                }
            }
            for (int i = 0; i < width; ++i) {
                for (int axis = 0; axis < 3; ++axis) {
                    const auto stiffness = weights[q] * curl_weight(t, axis) * curl[i][axis];
                    const auto mass = weights[q] * mass_weight(t, axis) * value[i][axis];
                    force(t, i) += weights[q] * source(t, q) * polarization[axis] * value[i][axis];
                    for (int j = i; j < width; ++j)
                        matrix(t, width * i + j) += stiffness * curl[j][axis] - mass * value[j][axis];
                }
            }
        }
        // Complex symmetric, without Hermitian conjugation in the PML.
        for (int i = 0; i < width; ++i)
            for (int j = 0; j < i; ++j)
                matrix(t, width * i + j) = matrix(t, width * j + i);
    });
    return {std::move(matrix), std::move(force)};
}

MaxwellPlan::MaxwellPlan(const Space &space, int order, bool magnetic_x, bool magnetic_y,
                         const std::vector<std::array<int, 2>> &seam)
    : transverse(order == 1 ? 3 : (order == 2 ? 8 : 15)), width(order == 1 ? 6 : (order == 2 ? 14 : 25)) {
    const auto &cells = space.cells();
    const auto &nodes = space.points();
    curved = cells.cols() == 6;
    constexpr auto limit = std::numeric_limits<int>::max();
    if ((order < 1 || order > 3) || nodes.cols() != 2 || (!curved && cells.cols() != 3) || !cells.rows() ||
        cells.rows() >= limit / (width * width) || nodes.rows() >= limit)
        throw std::invalid_argument("Expected degree 1, 2 or 3 on a supported triangular mesh");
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
            if (curved) {
                cell.edge_offset[i] =
                    (nodes.row(cells(t, 3 + i)) - 0.5 * (nodes.row(a) + nodes.row(b))).transpose();
            } else {
                cell.edge_offset[i].setZero();
            }
        }
    }
    // Each radial seam runs outwards from the common center. Leave both
    // traces free here. The complex phase constraint is applied to the pencil.
    std::set<std::pair<int, int>> radial;
    if (!seam.empty()) {
        if (seam.size() < 2 || seam.front()[0] != seam.front()[1] || magnetic_x || magnetic_y)
            throw std::invalid_argument("Invalid rotational seam");
        for (size_t j = 1; j < seam.size(); ++j)
            for (int face = 0; face < 2; ++face) {
                std::pair<int, int> key = std::minmax(seam[j - 1][face], seam[j][face]);
                if (!edges.count(key) || edges.at(key).count != 1 || !radial.insert(key).second)
                    throw std::invalid_argument("Expected distinct radial boundary edges");
            }
    }
    const double xmin = nodes.col(0).minCoeff(), ymin = nodes.col(1).minCoeff();
    for (auto &[key, edge] : edges) {
        // A magnetic mirror is the natural boundary of the curl weak form.
        const bool natural = (magnetic_x && nodes(key.first, 0) == xmin && nodes(key.second, 0) == xmin) ||
                             (magnetic_y && nodes(key.first, 1) == ymin && nodes(key.second, 1) == ymin);
        if (edge.count == 1 && !natural && !radial.count(key)) {
            vertex[key.first] = vertex[key.second] = -1;
        } else {
            edge.trace = size_;
            for (int i = 0; i < order; ++i)
                companion.push_back(size_++);
            if (order >= 2) {
                edge.midpoint = size_;
                size_ += order - 1;
            }
        }
    }
    for (int &number : vertex)
        if (number == 0)
            number = size_++;
    for (size_t j = 0; j < seam.size(); ++j) {
        int a = seam[j][0], b = seam[j][1];
        if ((vertex[a] < 0) != (vertex[b] < 0))
            throw std::invalid_argument("Mismatched seam endpoints");
        if (vertex[a] >= 0)
            seam_pairs.push_back({vertex[a], vertex[b], 1});
        if (!j)
            continue;
        int u = seam[j - 1][0], v = seam[j - 1][1];
        const Edge &first = edges.at(std::minmax(u, a)), &last = edges.at(std::minmax(v, b));
        // Reversing an edge also interchanges the two endpoint-weighted traces.
        bool flip = (u < a) != (v < b);
        for (int i = 0; i < order; ++i)
            seam_pairs.push_back({first.trace + i, last.trace + (flip ? order - 1 - i : i), flip ? -1 : 1});
        for (int i = 0; i < order - 1; ++i)
            seam_pairs.push_back({first.midpoint + i, last.midpoint + (flip ? order - 2 - i : i), 1});
    }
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
            } else if (order == 3) {
                local[3 + i] = edge.trace < 0 ? -1 : edge.trace + 1;
                local[6 + i] = edge.trace < 0 ? -1 : edge.trace + 2;
                local[18 + i] = edge.midpoint;
                local[21 + i] = edge.midpoint < 0 ? -1 : edge.midpoint + 1;
            }
        }
        if (order == 2) {
            companion.push_back(size_);
            local[6] = size_++;
            companion.push_back(size_);
            local[7] = size_++;
        } else if (order == 3) {
            for (int i = 9; i < 15; ++i) {
                companion.push_back(size_);
                local[i] = size_++;
            }
            local[24] = size_++;
        }
    }
    if (!size_)
        throw std::invalid_argument("No interior Maxwell degrees of freedom");
    left_pattern = pattern(transverse);
    right_pattern = pattern(width);
    if (curved || order == 3) {
        // Symmetric degree-six rule. The mapped curl integrand is rational.
        weights_.resize(12);
        for (int i = 0; i < 3; ++i) {
            for (int family = 0; family < 4; ++family) {
                Eigen::Vector3d p;
                double a = family == 0 ? 0.249286745170910 : 0.063089014491502;
                p[i] = family < 2 ? 1 - 2 * a : 0.310352451033785;
                p[(i + 1) % 3] = family < 2 ? a : (family == 2 ? 0.636502499121399 : 0.053145049844816);
                p[(i + 2) % 3] = 1 - p[i] - p[(i + 1) % 3];
                weights_[points.size()] =
                    family == 0 ? 0.116786275726379 : (family == 1 ? 0.050844906370207 : 0.082851075618374);
                points.push_back(p);
            }
        }
        if (!curved)
            return;
        cell_weights_.resize(weights_.size(), cells.rows());
        for (int t = 0; t < cells.rows(); ++t) {
            const auto &cell = triangles[t];
            for (int q = 0; q < weights_.size(); ++q) {
                double determinant = deformation(cell, points[q]).determinant();
                cell_weights_(q, t) = weights_[q] * determinant;
            }
            cell_weights_.col(t) /= cell_weights_.col(t).sum();
        }
        return;
    }
    weights_.resize(order == 1 ? 3 : 6);
    for (int q = 0; q < weights_.size(); ++q) {
        double coordinate = order == 1 ? 1. / 6 : (q < 3 ? 0.445948490915965 : 0.091576213509771);
        weights_[q] = order == 1 ? 1. / 3 : (q < 3 ? 0.223381589678011 : 0.109951743655322);
        Eigen::Vector3d point = Eigen::Vector3d::Constant(coordinate);
        point[q % 3] = 1 - 2 * coordinate;
        points.push_back(point);
    }
}

Matrix MaxwellPlan::interpolation() const {
    // Centroid first, then the quadrature locations used for both fields and assembly.
    Matrix shapes(points.size() + 1, curved ? 6 : 3);
    for (int q = 0; q < shapes.rows(); ++q) {
        Eigen::Vector3d p = Eigen::Vector3d::Constant(1. / 3);
        if (q)
            p = points[q - 1];
        for (int i = 0; i < 3; ++i) {
            shapes(q, i) = curved ? p[i] * (2 * p[i] - 1) : p[i];
            if (curved)
                shapes(q, 3 + i) = 4 * p[i] * p[(i + 1) % 3];
        }
    }
    return shapes;
}

Eigen::Matrix2d MaxwellPlan::deformation(const Triangle &cell, const Eigen::Vector3d &p) const {
    // Derivative of the P2 map relative to the straight physical triangle.
    Eigen::Matrix2d jacobian = Eigen::Matrix2d::Identity();
    for (int i = 0; i < 3; ++i) {
        int j = (i + 1) % 3;
        jacobian += 4 * cell.edge_offset[i] * (p[i] * cell.gradient[j] + p[j] * cell.gradient[i]).transpose();
    }
    if (!jacobian.allFinite() ||
        jacobian.determinant() <= 64 * std::numeric_limits<double>::epsilon() * jacobian.squaredNorm())
        throw std::invalid_argument("Folded or singular Maxwell element");
    return jacobian;
}

MaxwellPlan::Basis MaxwellPlan::evaluate(const Triangle &cell, const Eigen::Vector3d &p, double k) const {
    Basis basis;
    std::array<Eigen::Vector2d, 3> g;
    // Covariant Piola for edge traces. The gradient cross products below
    // transform the scalar curls by the reciprocal Jacobian determinant.
    if (curved) {
        const Eigen::Matrix2d piola = deformation(cell, p).inverse().transpose();
        for (int i = 0; i < 3; ++i)
            g[i] = piola * cell.gradient[i] / k;
    } else {
        for (int i = 0; i < 3; ++i)
            g[i] = cell.gradient[i] / k;
    }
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
        } else if (transverse == 15) {
            // Bernstein polynomials use the global edge orientation. The
            // P3 scalar gradients lie in the same Nedelec space.
            const int a = cell.sign[i] > 0 ? i : j;
            const int b = cell.sign[i] > 0 ? j : i;
            auto weighted = [&](int slot, int u, int v, double factor) {
                const double value = factor * p[u] * p[v];
                basis.mixed[slot] = value * w;
                basis.curl[slot] = value * curl + factor * cross(p[u] * g[v] + p[v] * g[u], w);
            };
            weighted(i, a, a, 1);
            weighted(3 + i, a, b, 2);
            weighted(6 + i, b, b, 1);
            // Multiply two independent zero-trace Whitney bubbles by P1.
            if (i < 2)
                for (int n = 0; n < 3; ++n)
                    weighted(9 + 3 * i + n, (i + 2) % 3, n, 3);

            basis.scalar[i] = p[i] * p[i] * p[i];
            basis.mixed[15 + i] = -3 * p[i] * p[i] * g[i];
            for (int n = 0; n < 2; ++n) {
                const int u = n ? b : a, v = n ? a : b, slot = 3 + i + 3 * n;
                basis.scalar[slot] = 3 * p[u] * p[u] * p[v];
                basis.mixed[15 + slot] = -3 * p[u] * (2 * p[v] * g[u] + p[u] * g[v]);
            }
            if (i == 0) {
                basis.scalar[9] = 6 * p[0] * p[1] * p[2];
                basis.mixed[24] = -6 * (p[1] * p[2] * g[0] + p[0] * p[2] * g[1] + p[0] * p[1] * g[2]);
            }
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
    if (!std::isfinite(k) || k <= 0 ||
        (mu.rows() != static_cast<Eigen::Index>(triangles.size()) &&
         mu.rows() != static_cast<Eigen::Index>(triangles.size()) * (1 + weights_.size())) ||
        mu.cols() != 3 || !mu.allFinite() || (mu.array() == Complex(0)).any())
        throw std::invalid_argument("Invalid wavenumber or magnetic tensors");
}

MaxwellPlan::Pattern MaxwellPlan::pattern(int dimension) const {
    // All products fit in int by the constructor's cells * width² bound.
    const int stride = dimension * (dimension + 1) / 2;
    std::vector<std::vector<std::pair<int, int>>> columns(size_);
    for (int t = 0; t < static_cast<int>(triangles.size()); ++t) {
        const auto &indices = triangles[t].dof;
        for (int j = 0; j < dimension; ++j) {
            if (indices[j] < 0)
                continue;
            for (int i = 0; i < dimension; ++i) {
                if (indices[i] < 0)
                    continue;
                // Both halves of the complex symmetric pencil use the same value.
                int u = std::max(i, j), v = std::min(i, j);
                columns[indices[j]].emplace_back(indices[i], t * stride + u * (u + 1) / 2 + v);
            }
        }
    }
    Pattern result;
    result.outer.reserve(size_ + 1);
    result.terms.reserve(triangles.size() * dimension * dimension);
    for (auto &column : columns) {
        result.outer.push_back(static_cast<int>(result.rows.size()));
        // Sorting by row then packed offset preserves cell order within each entry.
        std::sort(column.begin(), column.end());
        int previous = -1;
        for (auto [row, term] : column) {
            if (row != previous) {
                result.rows.push_back(row);
                result.offsets.push_back(static_cast<int>(result.terms.size()));
                previous = row;
            }
            result.terms.push_back(term);
        }
    }
    result.outer.push_back(static_cast<int>(result.rows.size()));
    result.offsets.push_back(static_cast<int>(result.terms.size()));
    return result;
}

ComplexSparse MaxwellPlan::Pattern::reduce(const ComplexMatrix &local, int workers) const {
    const int size = static_cast<int>(outer.size()) - 1;
    ComplexSparse result(size, size);
    result.resizeNonZeros(rows.size());
    std::copy(outer.begin(), outer.end(), result.outerIndexPtr());
    std::copy(rows.begin(), rows.end(), result.innerIndexPtr());
    Complex *values = result.valuePtr();
    detail::parallel(
        static_cast<int>(rows.size()), workers,
        [&](int entry) {
            Complex sum{};
            for (int i = offsets[entry]; i < offsets[entry + 1]; ++i)
                sum += local.data()[terms[i]];
            if (!std::isfinite(sum.real()) || !std::isfinite(sum.imag()))
                throw std::overflow_error("Nonfinite Maxwell entry");
            values[entry] = sum;
        },
        4096);
    return result;
}

std::pair<ComplexSparse, ComplexSparse> MaxwellPlan::assemble(double k, const ComplexMatrix &eps,
                                                              const ComplexMatrix &mu, int workers) const {
    if (workers < 1 || workers > 64)
        throw std::invalid_argument("workers must be between 1 and 64");
    validate(k, mu);
    if (eps.rows() != mu.rows() || eps.cols() != 3 || !eps.allFinite())
        throw std::invalid_argument("Expected finite cell permittivities");
    const int count = static_cast<int>(triangles.size());
    ComplexMatrix left(transverse * (transverse + 1) / 2, count), right(width * (width + 1) / 2, count);
    detail::parallel(
        count, workers,
        [&](int t) {
            const auto &cell = triangles[t];
            auto a = left.col(t);
            auto b = right.col(t);
            a.setZero();
            b.setZero();
            for (int q = 0; q < weights_.size(); ++q) {
                auto basis = evaluate(cell, points[q], k);
                double w = (curved ? cell_weights_(q, t) : weights_[q]) * cell.area * k * k;
                const int sample = mu.rows() == count ? t : (q + 1) * count + t;
                for (int i = 0; i < width; ++i) {
                    const auto &u = basis.mixed[i];
                    for (int j = 0; j <= i; ++j) {
                        const auto &v = basis.mixed[j];
                        double x = u.x() * v.x(), y = u.y() * v.y();
                        const int entry = i * (i + 1) / 2 + j;
                        if (i < transverse)
                            a[entry] += w * (x * eps(sample, 0) + y * eps(sample, 1) -
                                             basis.curl[i] * basis.curl[j] / mu(sample, 2));
                        b[entry] += w * (x / mu(sample, 1) + y / mu(sample, 0));
                        if (j >= transverse)
                            b[entry] -= w * eps(sample, 2) * basis.scalar[i - transverse] *
                                        basis.scalar[j - transverse];
                    }
                }
            }
        },
        64);
    return {left_pattern.reduce(left, workers), right_pattern.reduce(right, workers)};
}

// Linear pencil in n = beta/k, with unknowns (Et, Ez, n Et). The
// longitudinal test equation uses physical Ez, so xz and zx are independent.
std::pair<ComplexSparse, ComplexSparse> MaxwellPlan::tensor(double k, const ComplexMatrix &eps,
                                                           const ComplexMatrix &mu, int workers) const {
    validate(k, mu);
    if (eps.rows() != mu.rows() || eps.cols() != 9 || !eps.allFinite() || workers < 1 || workers > 64)
        throw std::invalid_argument("Expected nine finite permittivities and 1 to 64 workers");
    const int count = static_cast<int>(triangles.size());
    const int stride = width * width;
    if (count > (std::numeric_limits<int>::max() - size_) / stride)
        throw std::overflow_error("Tensor pencil too large");
    const int dimension = size_ + static_cast<int>(companion.size());
    std::vector<int> extra(size_, -1);
    using Entry = Eigen::Triplet<Complex>;
    std::vector<Entry> left, right;
    for (int index : companion) {
        int row = size_ + static_cast<int>(left.size());
        extra[index] = row;
        left.emplace_back(row, row, 1.);
        right.emplace_back(row, index, 1.);
    }
    const Complex imaginary(0, 1);
    ComplexMatrix a = ComplexMatrix::Zero(stride, count), b = ComplexMatrix::Zero(stride, count);
    detail::parallel(
        count, workers,
        [&](int t) {
            const auto &cell = triangles[t];
            for (int q = 0; q < weights_.size(); ++q) {
                auto basis = evaluate(cell, points[q], k);
                double w = (curved ? cell_weights_(q, t) : weights_[q]) * cell.area * k * k;
                const int sample = mu.rows() == count ? t : (q + 1) * count + t;
                auto e = eps.row(sample);
                for (int i = 0; i < width; ++i) {
                    const auto &u = basis.mixed[i];
                    for (int j = 0; j < width; ++j) {
                        const auto &v = basis.mixed[j];
                        const int entry = i * width + j;
                        Complex mass = u.x() * v.x() / mu(sample, 1) + u.y() * v.y() / mu(sample, 0);
                        if (i < transverse && j < transverse) {
                            a(entry, t) += w * (u.x() * (e[0] * v.x() + e[1] * v.y()) +
                                                u.y() * (e[3] * v.x() + e[4] * v.y()) -
                                                basis.curl[i] * basis.curl[j] / mu(sample, 2));
                            b(entry, t) += w * mass;
                        } else if (i < transverse) {
                            a(entry, t) += w * (u.x() * e[2] + u.y() * e[5]) * basis.scalar[j - transverse];
                            b(entry, t) -= w * imaginary * mass;
                        } else if (j < transverse) {
                            a(entry, t) += w * basis.scalar[i - transverse] * (e[6] * v.x() + e[7] * v.y());
                            b(entry, t) += w * imaginary * mass;
                        } else {
                            a(entry, t) +=
                                w *
                                (e[8] * basis.scalar[i - transverse] * basis.scalar[j - transverse] - mass);
                        }
                    }
                }
            }
        },
        64);
    for (int t = 0; t < count; ++t) {
        const auto &indices = triangles[t].dof;
        for (int i = 0; i < width; ++i)
            for (int j = 0; j < width; ++j) {
                int row = indices[i], col = indices[j];
                if (row < 0 || col < 0)
                    continue;
                left.emplace_back(row, col, a(i * width + j, t));
                if (i < transverse || j < transverse)
                    right.emplace_back(row, i < transverse && j < transverse ? extra[col] : col,
                                       b(i * width + j, t));
            }
    }
    ComplexSparse lhs(dimension, dimension), rhs(dimension, dimension);
    lhs.setFromTriplets(left.begin(), left.end());
    rhs.setFromTriplets(right.begin(), right.end());
    if (!lhs.coeffs().allFinite() || !rhs.coeffs().allFinite())
        throw std::overflow_error("Nonfinite tensor pencil");
    return {std::move(lhs), std::move(rhs)};
}

std::pair<ComplexMatrix, ComplexMatrix> MaxwellPlan::fields(double k, const ComplexMatrix &mu,
                                                            const ComplexVector &indices,
                                                            const ComplexMatrix &field) const {
    validate(k, mu);
    const auto rows = 3 * static_cast<Eigen::Index>(triangles.size()) * (weights_.size() + 1);
    if (!indices.size() || field.rows() != size_ || field.cols() != indices.size() || !indices.allFinite() ||
        !field.allFinite() ||
        indices.size() >
            std::numeric_limits<Eigen::Index>::max() / rows / static_cast<Eigen::Index>(sizeof(Complex)))
        throw std::invalid_argument("Invalid mode coefficients");
    ComplexMatrix electric(rows, indices.size()), magnetic(rows, indices.size());
    const Complex imaginary(0, 1);
    const int count = static_cast<int>(triangles.size());
    for (int t = 0; t < count; ++t) {
        const auto &cell = triangles[t];
        for (int q = 0; q <= weights_.size(); ++q) {
            Eigen::Vector3d point = Eigen::Vector3d::Constant(1. / 3);
            if (q)
                point = points[q - 1];
            auto basis = evaluate(cell, point, k);
            int row = 3 * (q * count + t);
            const int sample = mu.rows() == count ? t : q * count + t;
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
                magnetic(row, m) = -indices[m] * dy / (376.730313412 * mu(sample, 0));
                magnetic(row + 1, m) = indices[m] * dx / (376.730313412 * mu(sample, 1));
                magnetic(row + 2, m) = -imaginary * curl / (376.730313412 * mu(sample, 2));
            }
        }
    }
    return {std::move(electric), std::move(magnetic)};
}
} // namespace optifem
