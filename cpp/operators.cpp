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
        return weights[t] * local(t, k);
    });
}
} // namespace

std::pair<Sparse, Sparse> detail::mode_operators(const Cells &nodes, const Points &mass,
                                                 const Points &stiffness, const std::vector<int> &interior,
                                                 int size, const Vector &index, double shift, double scale,
                                                 int workers) {
    Assembly assembly(nodes, size, &interior);
    Sparse metric = assembly.build<double>(workers, [&](int t, int k) { return mass(t, k); });
    Sparse positive = assembly.build<double>(workers, [&](int t, int k) {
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
} // namespace optifem
