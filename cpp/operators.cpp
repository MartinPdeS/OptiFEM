#include "adapt.hpp"
#include <algorithm>
#include <numeric>

namespace optifem {
namespace {
// Store local column positions in cell order. Each worker owns a complete
// global column, so summation order is independent of the worker count.
class Assembly {
    const Cells &nodes;
    const std::vector<int> *interior;
    std::vector<int> offsets, positions;
    int global(int vertex) const { return interior ? (*interior)[vertex] : vertex; }

  public:
    Assembly(const Cells &connectivity, int size, const std::vector<int> *indices = nullptr)
        : nodes(connectivity), interior(indices), offsets(size_t(size) + 1) {
        for (int k = 0; k < nodes.size(); ++k) {
            int col = global(nodes.data()[k]);
            if (col >= 0)
                ++offsets[col + 1];
        }
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        positions.resize(offsets.back());
        auto cursor = offsets;
        for (int k = 0; k < nodes.size(); ++k) {
            int col = global(nodes.data()[k]);
            if (col >= 0)
                positions[cursor[col]++] = k;
        }
    }

    template <class Scalar, class Entry> Eigen::SparseMatrix<Scalar> build(int workers, Entry entry) const {
        const int size = offsets.size() - 1, width = nodes.cols();
        using Item = std::pair<int, Scalar>;
        std::vector<std::vector<Item>> columns(size);
        detail::parallel(size, workers, [&](int col) {
            auto &out = columns[col];
            out.reserve((offsets[col + 1] - offsets[col]) * width);
            for (int k = offsets[col]; k < offsets[col + 1]; ++k) {
                int t = positions[k] / width, j = positions[k] % width;
                for (int i = 0; i < width; ++i) {
                    const int row = global(nodes(t, i));
                    if (row < 0)
                        continue;
                    const Scalar value = entry(t, i * width + j);
                    if (value != Scalar{})
                        out.emplace_back(row, value);
                }
            }
            std::stable_sort(out.begin(), out.end(),
                             [](const Item &a, const Item &b) { return a.first < b.first; });
            size_t count = 0;
            for (const auto &item : out) {
                if (count && out[count - 1].first == item.first)
                    out[count - 1].second += item.second;
                else
                    out[count++] = item;
            }
            out.resize(count);
        });
        // The Space constructor bounds the total number of local entries
        // by the sparse index limit. Allocate once before concurrent writes.
        Eigen::SparseMatrix<Scalar> result(size, size);
        int *outer = result.outerIndexPtr();
        outer[0] = 0;
        for (int col = 0; col < size; ++col)
            outer[col + 1] = outer[col] + columns[col].size();
        result.resizeNonZeros(outer[size]);
        int *rows = result.innerIndexPtr();
        Scalar *values = result.valuePtr();
        detail::parallel(size, workers, [&](int col) {
            int k = outer[col];
            for (const auto &[row, value] : columns[col]) {
                if (!Eigen::numext::isfinite(value))
                    throw std::overflow_error("Nonfinite matrix entry");
                rows[k] = row;
                values[k++] = value;
            }
        });
        return result;
    }
};

template <class Weights>
auto assemble(int size, const Cells &nodes, const Points &local, const Weights &weights, int workers) {
    if (weights.size() != nodes.rows() || !weights.allFinite())
        throw std::invalid_argument("Invalid coefficient vector");
    return Assembly(nodes, size).build<typename Weights::Scalar>(workers, [&](int t, int k) {
        const int width = nodes.cols();
        const int offset = local.cols() == width * width ? k : packed(k / width, k % width);
        return weights[t] * local(t, offset);
    });
}
Points expand(const Points &entries, int width) {
    Points result(entries.rows(), width * width);
    for (int i = 0; i < width; ++i)
        for (int j = 0; j < width; ++j)
            result.col(i * width + j) = entries.col(packed(i, j));
    return result;
}
} // namespace

Points Space::local_stiffness() const {
    return expand(stiffness_, cells_.cols());
}
Points Space::local_mass() const {
    return expand(mass_, cells_.cols());
}

Points Space::elastic_product(const Eigen::Ref<const Points> &gradients, const Eigen::Ref<const Vector> &mu,
                              const Eigen::Ref<const Vector> &lambda, const Eigen::Ref<const Points> &u,
                              int workers) const {
    const int count = cells_.rows(), n = points_.rows();
    if (cells_.cols() != 4 || gradients.rows() != count || gradients.cols() != 12 || u.rows() != n ||
        u.cols() != 3 || mu.size() != count || lambda.size() != count || workers < 1 || workers > 64 ||
        !u.allFinite())
        throw std::invalid_argument("Invalid linear elastic product");
    const int parts = std::min({workers, std::max(1, count / 4096), 1 + (1 << 23) / n / 3});
    Points forces = Points::Zero(Eigen::Index(n) * parts, 3);
    detail::parallel(
        parts, workers,
        [&](int part) {
            for (int t = int64_t(count) * part / parts; t < int64_t(count) * (part + 1) / parts; ++t) {
                Eigen::Map<const Eigen::Matrix<double, 3, 4>> grad(gradients.row(t).data());
                Eigen::Matrix<double, 3, 4> displacement;
                for (int i = 0; i < 4; ++i)
                    displacement.col(i) = u.row(cells_(t, i)).transpose();
                const Eigen::Matrix3d du = displacement * grad.transpose();
                Eigen::Matrix3d stress = mu[t] * (du + du.transpose());
                stress.diagonal().array() += lambda[t] * du.trace();
                for (int i = 0; i < 4; ++i)
                    forces.row(Eigen::Index(part) * n + cells_(t, i)) +=
                        (measures_[t] * (stress * grad.col(i))).transpose();
            }
        },
        1);
    for (int part = 1; part < parts; ++part)
        forces.topRows(n) += forces.middleRows(Eigen::Index(part) * n, n);
    forces.conservativeResize(n, 3);
    if (!forces.allFinite())
        throw std::overflow_error("Nonfinite elastic product");
    return forces;
}

Vector Space::diagonal(const Vector &diffusion, const Vector &reaction, const Vector &boundary) const {
    if (diffusion.size() != cells_.rows() || reaction.size() != cells_.rows() ||
        boundary.size() != facets_.rows() || !diffusion.allFinite() || !reaction.allFinite() ||
        !boundary.allFinite())
        throw std::invalid_argument("Invalid coefficients");
    Vector result = Vector::Zero(points_.rows());
    for (int t = 0; t < cells_.rows(); ++t)
        for (int i = 0; i < cells_.cols(); ++i) {
            const int k = packed(i, i);
            result[cells_(t, i)] += diffusion[t] * stiffness_(t, k) + reaction[t] * mass_(t, k);
        }
    for (int t = 0; t < facets_.rows(); ++t)
        for (int i = 0; i < facets_.cols(); ++i)
            result[facets_(t, i)] += boundary[t] * boundary_mass_(t, i * (facets_.cols() + 1));
    return result;
}

Matrix Space::apply(const Matrix &data, const Vector &diffusion, const Vector &reaction,
                    const Vector &boundary, int workers) const {
    if (data.rows() != points_.rows() || !data.cols() || diffusion.size() != cells_.rows() ||
        reaction.size() != cells_.rows() || boundary.size() != facets_.rows() || !data.allFinite() ||
        !diffusion.allFinite() || !reaction.allFinite() || !boundary.allFinite())
        throw std::invalid_argument("Invalid field or coefficients");
    Matrix result = Matrix::Zero(data.rows(), data.cols());
    if (workers < 1 || workers > 64)
        throw std::invalid_argument("Invalid worker count");
    // Splitting a column requires private scatter storage. Bound extra scratch to 64 MiB.
    const int splits =
        std::max<int64_t>(1, std::min<int64_t>(std::min<int64_t>(workers / data.cols(), cells_.rows() / 8192),
                                               1 + (64LL << 20) / (sizeof(double) * data.size())));
    Matrix scratch = Matrix::Zero(data.rows(), (splits - 1) * data.cols());
    detail::parallel(
        data.cols() * splits, workers,
        [&](int task) {
            const int col = task / splits, part = task % splits;
            auto out = part ? scratch.col(col * (splits - 1) + part - 1) : result.col(col);
            const int start = int64_t(cells_.rows()) * part / splits;
            const int end = int64_t(cells_.rows()) * (part + 1) / splits;
            auto accumulate = [&](auto width) {
                for (int t = start; t < end; ++t)
                    for (int i = 0; i < width; ++i) {
                        double sum = 0;
                        for (int j = 0; j < width; ++j) {
                            const int k = packed(i, j);
                            sum += (diffusion[t] * stiffness_(t, k) + reaction[t] * mass_(t, k)) *
                                   data(cells_(t, j), col);
                        }
                        out[cells_(t, i)] += sum;
                    }
            };
            if (cells_.cols() == 4)
                accumulate(std::integral_constant<int, 4>{});
            else
                accumulate(int(cells_.cols()));
            for (int t = int64_t(facets_.rows()) * part / splits;
                 t < int64_t(facets_.rows()) * (part + 1) / splits; ++t)
                if (boundary[t] != 0)
                    for (int i = 0; i < facets_.cols(); ++i)
                        for (int j = 0; j < facets_.cols(); ++j)
                            out[facets_(t, i)] += boundary[t] * boundary_mass_(t, i * facets_.cols() + j) *
                                                  data(facets_(t, j), col);
        },
        1);
    for (int col = 0; col < data.cols(); ++col)
        for (int part = 0; part < splits - 1; ++part)
            result.col(col) += scratch.col(col * (splits - 1) + part);
    if (!result.allFinite())
        throw std::overflow_error("Nonfinite matrix-free result");
    return result;
}

std::pair<Sparse, Sparse> detail::mode_operators(const Cells &nodes, const Points &mass,
                                                 const Points &stiffness, const std::vector<int> &interior,
                                                 int size, const Vector &index, double shift, double scale,
                                                 int workers) {
    Assembly assembly(nodes, size, &interior);
    Sparse metric = assembly.build<double>(
        workers, [&](int t, int k) { return mass(t, packed(k / nodes.cols(), k % nodes.cols())); });
    Sparse positive = assembly.build<double>(workers, [&](int t, int k) {
        k = packed(k / nodes.cols(), k % nodes.cols());
        return (shift - index[t] * index[t]) * mass(t, k) + scale * stiffness(t, k);
    });
    return {std::move(metric), std::move(positive)};
}

Sparse Space::stiffness(const Vector &coefficient, int workers) const {
    return assemble(points_.rows(), cells_, stiffness_, coefficient, workers);
}

ComplexSparse Space::complex_stiffness(const ComplexVector &coefficient, int workers) const {
    return assemble(points_.rows(), cells_, stiffness_, coefficient, workers);
}

Sparse Space::mass(const Vector &coefficient, int workers) const {
    return assemble(points_.rows(), cells_, mass_, coefficient, workers);
}

ComplexSparse Space::complex_mass(const ComplexVector &coefficient, int workers) const {
    return assemble(points_.rows(), cells_, mass_, coefficient, workers);
}

Sparse Space::boundary_mass(const Vector &coefficient, int workers) const {
    return assemble(points_.rows(), facets_, boundary_mass_, coefficient, workers);
}

ComplexSparse Space::complex_boundary_mass(const ComplexVector &coefficient, int workers) const {
    return assemble(points_.rows(), facets_, boundary_mass_, coefficient, workers);
}

AssemblyPlan::Incidence::Incidence(const Cells &cells, int n) : offsets(n + 1), entries(cells.size()) {
    for (int k = 0; k < cells.size(); ++k)
        ++offsets[cells.data()[k] + 1];
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    auto cursor = offsets;
    for (int k = 0; k < cells.size(); ++k)
        entries[cursor[cells.data()[k]]++] = k;
}

AssemblyPlan::AssemblyPlan(const Space &space, int workers)
    : space_(space), volume_(space.cells_, space.points_.rows()),
      surface_(space.facets_, space.points_.rows()), offsets_(space.points_.rows() + 1) {
    const auto &cells = space_.cells_;
    const int n = space.points_.rows(), width = cells.cols();
    // Bound temporary memory by constructing a chunk of columns at a time.
    for (int first = 0; first < n;) {
        const int length = std::min(8192, n - first);
        std::vector<std::vector<int>> columns(length);
        detail::parallel(length, workers, [&](int k) {
            const int j = k + first;
            auto &rows = columns[k];
            for (int p = volume_.offsets[j]; p < volume_.offsets[j + 1]; ++p) {
                const auto *cell = cells.data() + (volume_.entries[p] / width) * width;
                rows.insert(rows.end(), cell, cell + width);
            }
            std::sort(rows.begin(), rows.end());
            rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
        });
        for (auto &rows : columns) {
            rows_.insert(rows_.end(), rows.begin(), rows.end());
            offsets_[++first] = rows_.size();
        }
    }
}

size_t AssemblyPlan::bytes() const {
    return sizeof(int) *
           (volume_.offsets.capacity() + volume_.entries.capacity() + surface_.offsets.capacity() +
            surface_.entries.capacity() + offsets_.capacity() + rows_.capacity());
}

Sparse AssemblyPlan::assemble(const Vector &diffusion, const Vector &reaction, const Vector &boundary,
                              int workers) const {
    if (diffusion.size() != space_.cells_.rows() || reaction.size() != diffusion.size() ||
        boundary.size() != space_.facets_.rows() || !diffusion.allFinite() || !reaction.allFinite() ||
        !boundary.allFinite())
        throw std::invalid_argument("Invalid coefficients");
    const int n = space_.points_.rows();
    Sparse result(n, n);
    result.resizeNonZeros(rows_.size());
    std::copy(offsets_.begin(), offsets_.end(), result.outerIndexPtr());
    std::copy(rows_.begin(), rows_.end(), result.innerIndexPtr());
    std::fill_n(result.valuePtr(), rows_.size(), 0.);
    detail::parallel(n, workers, [&](int j) {
        const auto first = rows_.begin() + offsets_[j], last = rows_.begin() + offsets_[j + 1];
        auto scatter = [&](const Incidence &map, const Cells &cells, bool surface) {
            int width = cells.cols();
            for (int p = map.offsets[j]; p < map.offsets[j + 1]; ++p) {
                const int t = map.entries[p] / width, col = map.entries[p] % width;
                for (int i = 0; i < width; ++i) {
                    const auto pos = std::lower_bound(first, last, cells(t, i)) - rows_.begin();
                    const int k = packed(i, col);
                    result.valuePtr()[pos] +=
                        surface ? boundary[t] * space_.boundary_mass_(t, i * width + col)
                                : diffusion[t] * space_.stiffness_(t, k) + reaction[t] * space_.mass_(t, k);
                }
            }
        };
        scatter(volume_, space_.cells_, false);
        scatter(surface_, space_.facets_, true);
    });
    if (!result.coeffs().allFinite())
        throw std::overflow_error("Nonfinite assembly");
    return result;
}
} // namespace optifem
