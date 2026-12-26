#include "adapt.hpp"
#include "maxwell.hpp"
#include <Eigen/Jacobi>
#include <Eigen/LU>
#include <algorithm>
#include <map>
#include <memory>
#include <sstream>

namespace optifem {
namespace {
using Rows = Eigen::SparseMatrix<Complex, Eigen::RowMajor>;

struct Patch {
    std::vector<int> indices;
    ComplexMatrix inverse;
    ComplexVector input, output;
};
} // namespace

std::pair<Cells, Cells> tetra_edges(const Cells &cells) {
    if (cells.cols() != 4 || !cells.rows() || cells.rows() > std::numeric_limits<int>::max() / 6 ||
        cells.minCoeff() < 0)
        throw std::invalid_argument("Expected nonnegative tetrahedral connectivity");

    struct Entry {
        std::int64_t a, b;
        int offset;
    };
    std::vector<Entry> entries;
    entries.reserve(6 * cells.rows());
    for (int t = 0; t < cells.rows(); ++t)
        for (int i = 0; i < 4; ++i)
            for (int j = i + 1; j < 4; ++j) {
                auto a = cells(t, i), b = cells(t, j);
                if (a == b)
                    throw std::invalid_argument("Duplicate tetrahedron vertex");
                entries.push_back({std::min(a, b), std::max(a, b), int(entries.size())});
            }
    std::sort(entries.begin(), entries.end(),
              [](const Entry &x, const Entry &y) { return x.a < y.a || (x.a == y.a && x.b < y.b); });
    Cells ids(cells.rows(), 6);
    int index = -1;
    std::int64_t a = -1, b = -1;
    for (const auto &edge : entries) {
        if (edge.a != a || edge.b != b) {
            a = edge.a;
            b = edge.b;
            ++index;
        }
        ids.data()[edge.offset] = index;
    }
    Cells edges(index + 1, 2);
    for (const auto &edge : entries) {
        const auto row = ids.data()[edge.offset];
        edges(row, 0) = edge.a;
        edges(row, 1) = edge.b;
    }
    return {std::move(edges), std::move(ids)};
}

EdgePattern::EdgePattern(const Cells &dofs, int n, int workers, bool assembled, bool reuse) {
    constexpr int bound = std::numeric_limits<int>::max();
    if (n < 1 || n >= bound || workers < 1 || workers > 64 || !dofs.rows() ||
        (dofs.cols() != 6 && dofs.cols() != 20) || dofs.size() > (bound - 1) / dofs.cols() ||
        dofs.minCoeff() < -1 || dofs.maxCoeff() >= n || n > dofs.size())
        throw std::invalid_argument("Invalid edge pattern dimensions or indices.");
    if (reuse)
        numbering = dofs;
    const int width = int(dofs.cols());
    // Each row owns a disjoint segment of the compressed matrix. Incidence
    // stays in cell order, so repeated contributions sum identically across workers.
    offsets.resize(n + 1);
    for (int i = 0; i < dofs.size(); ++i)
        if (dofs.data()[i] >= 0)
            ++offsets[dofs.data()[i] + 1];
    for (int row = 0; row < n; ++row)
        offsets[row + 1] += offsets[row];
    occurrences.resize(offsets.back());
    {
        auto cursor = offsets;
        for (int i = 0; i < dofs.size(); ++i)
            if (dofs.data()[i] >= 0)
                occurrences[cursor[dofs.data()[i]]++] = i;
    }
    if (assembled) {
        // All counts and their sum are bounded by local.size() checked above.
        outer.resize(n + 1);
        auto columns = [&](int row) {
            std::vector<int> ids;
            ids.reserve((offsets[row + 1] - offsets[row]) * width);
            for (int k = offsets[row]; k < offsets[row + 1]; ++k) {
                const int t = occurrences[k] / width;
                for (int j = 0; j < width; ++j)
                    if (dofs(t, j) >= 0)
                        ids.push_back(int(dofs(t, j)));
            }
            std::sort(ids.begin(), ids.end());
            ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
            return ids;
        };
        detail::parallel(n, workers, [&](int row) { outer[row + 1] = int(columns(row).size()); });
        outer[0] = 0;
        for (int row = 0; row < n; ++row)
            outer[row + 1] += outer[row];
        inner.resize(outer[n]);
        if (reuse)
            slots.resize(dofs.size() * width, -1);
        detail::parallel(n, workers, [&](int row) {
            const auto ids = columns(row);
            if (ids.empty())
                return;
            std::copy(ids.begin(), ids.end(), inner.begin() + outer[row]);
            if (!reuse)
                return;
            for (int k = offsets[row]; k < offsets[row + 1]; ++k) {
                const int index = occurrences[k], t = index / width;
                for (int j = 0; j < width; ++j) {
                    const int col = int(dofs(t, j));
                    if (col >= 0)
                        slots[index * width + j] =
                            outer[row] + int(std::lower_bound(ids.begin(), ids.end(), col) - ids.begin());
                }
            }
        });
    }
}

// The binding owns dense arguments until return. No pointers escape the call.
// Each patch owns its factor and scratch. Parallel gathers precede serial scatter.
std::tuple<ComplexVector, std::vector<double>, int, std::string>
solve_edges(const Points3C &local, const Cells &cells, const Cells &dofs, const ComplexVector &rhs,
            std::string method, double tolerance, int limit, int restart, int workers, bool fallback,
            const EdgePattern *prepared) {
    constexpr auto bound = std::numeric_limits<int>::max();
    if (rhs.size() == 0 || rhs.size() >= bound || !rhs.allFinite() || !local.allFinite() ||
        cells.rows() == 0 || cells.cols() != 4 || cells.rows() != dofs.rows() ||
        (dofs.cols() != 6 && dofs.cols() != 20) || local.rows() != cells.rows() ||
        local.cols() != dofs.cols() * dofs.cols() || local.size() >= bound || cells.minCoeff() < 0 ||
        dofs.minCoeff() < -1 || dofs.maxCoeff() >= rhs.size() || !(tolerance > 0 && tolerance < 1) ||
        limit < 1 || restart < 1 || workers < 1 || workers > 64 ||
        (method != "direct" && method != "iterative" && method != "fgmres" && method != "matrix_free"))
        throw std::invalid_argument("Invalid Maxwell edge system or solver options");

    const int n = int(rhs.size()), width = int(dofs.cols());
    const bool elementwise = method == "matrix_free";
    Rows matrix;
    std::unique_ptr<EdgePattern> owned;
    if (!prepared) {
        owned = std::make_unique<EdgePattern>(dofs, n, workers, !elementwise, false);
        prepared = owned.get();
    } else if (prepared->offsets.size() != size_t(n) + 1 || prepared->numbering.rows() != dofs.rows() ||
               prepared->numbering.cols() != width || prepared->numbering != dofs ||
               (!elementwise && prepared->outer.empty())) {
        throw std::invalid_argument("Maxwell pattern does not match the edge numbering.");
    }
    const auto &offsets = prepared->offsets;
    const auto &occurrences = prepared->occurrences;
    if (!elementwise) {
        matrix.resize(n, n);
        const auto &outer = prepared->outer;
        const auto &inner = prepared->inner;
        matrix.resizeNonZeros(outer[n]);
        std::copy(outer.begin(), outer.end(), matrix.outerIndexPtr());
        std::copy(inner.begin(), inner.end(), matrix.innerIndexPtr());
        auto values = matrix.valuePtr();
        detail::parallel(n, workers, [&](int row) {
            if (outer[row] == outer[row + 1])
                return;
            std::fill(values + outer[row], values + outer[row + 1], Complex{});
            for (int k = offsets[row]; k < offsets[row + 1]; ++k) {
                const int index = occurrences[k], t = index / width;
                for (int j = 0; j < width; ++j) {
                    const int col = int(dofs(t, j));
                    if (col < 0)
                        continue;
                    const int source = index * width + j;
                    const int destination = prepared->slots.empty()
                                                ? int(std::lower_bound(inner.begin() + outer[row],
                                                                       inner.begin() + outer[row + 1], col) -
                                                      inner.begin())
                                                : prepared->slots[source];
                    values[destination] += local.data()[source];
                }
            }
        });
        if (owned) {
            std::vector<int>().swap(owned->outer);
            std::vector<int>().swap(owned->inner);
            std::vector<int>().swap(owned->offsets);
            std::vector<int>().swap(owned->occurrences);
        }
    }
    const double norm = rhs.stableNorm();
    if (!std::isfinite(norm) || (!elementwise && !matrix.coeffs().allFinite()))
        throw std::invalid_argument("Maxwell assembly overflow");
    ComplexVector solution = ComplexVector::Zero(n);
    if (norm == 0)
        return {solution, {0.0}, 0, "zero"};

    const auto visit = [&](int row, auto consume) {
        if (elementwise) {
            for (int p = offsets[row]; p < offsets[row + 1]; ++p) {
                const int offset = occurrences[p], t = offset / width;
                for (int j = 0; j < width; ++j)
                    if (dofs(t, j) >= 0)
                        consume(int(dofs(t, j)), local.data()[offset * width + j]);
            }
        } else {
            for (Rows::InnerIterator entry(matrix, row); entry; ++entry)
                consume(int(entry.col()), entry.value());
        }
    };
    auto multiply = [&](const ComplexVector &input) {
        ComplexVector output(n);
        detail::parallel(
            n, workers,
            [&](int row) {
                Complex sum = 0;
                visit(row, [&](int column, Complex value) { sum += value * input[column]; });
                output[row] = sum;
            },
            2048);
        return output;
    };
    int iterations = 0;
    std::vector<double> history{1.0};
    if (method != "direct") {
        // Lexicographic edge pairs, then face triples. Include both moments
        // of each enriched entity in every incident vertex star.
        constexpr int vertices[10][3] = {{0, 1, -1}, {0, 2, -1}, {0, 3, -1}, {1, 2, -1}, {1, 3, -1},
                                         {2, 3, -1}, {0, 1, 2},  {0, 1, 3},  {0, 2, 3},  {1, 2, 3}};
        std::vector<Patch> patches;
        {
            std::map<std::int64_t, std::vector<int>> stars;
            std::vector<bool> seen(n);
            for (int t = 0; t < cells.rows(); ++t)
                for (int i = 0; i < width; ++i) {
                    const int id = int(dofs(t, i));
                    if (id < 0 || seen[id])
                        continue;
                    seen[id] = true;
                    for (auto v : vertices[width == 6 ? i : i / 2])
                        if (v >= 0)
                            stars[cells(t, v)].push_back(id);
                }
            if (stars.size() >= bound || std::find(seen.begin(), seen.end(), false) != seen.end())
                throw std::invalid_argument("Incomplete Maxwell numbering");
            for (auto &star : stars) {
                std::sort(star.second.begin(), star.second.end());
                star.second.erase(std::unique(star.second.begin(), star.second.end()), star.second.end());
                if (star.second.size() > 512)
                    throw std::invalid_argument("Excessive Maxwell vertex valence. Reduce local refinement.");
                patches.emplace_back();
                patches.back().indices = std::move(star.second);
            }
        }
        detail::parallel(
            int(patches.size()), workers,
            [&](int index) {
                auto &patch = patches[index];
                const auto &ids = patch.indices;
                const int size = int(ids.size());
                ComplexMatrix block(size, size);
                for (int i = 0; i < size; ++i) {
                    if (elementwise) {
                        block.row(i).setZero();
                        visit(ids[i], [&](int column, Complex value) {
                            auto it = std::lower_bound(ids.begin(), ids.end(), column);
                            if (it != ids.end() && *it == column)
                                block(i, it - ids.begin()) += value;
                        });
                    } else {
                        for (int j = 0; j < size; ++j)
                            block(i, j) = matrix.coeff(ids[i], ids[j]);
                    }
                    // Shift only local resonances. The true residual uses A.
                    block(i, i) -= Complex(0, 0.025 * std::abs(block(i, i)));
                }
                patch.inverse = block.partialPivLu().inverse();
                if (!patch.inverse.allFinite())
                    throw std::invalid_argument(
                        "Singular Maxwell patch. Check mesh quality or use direct LU.");
                patch.input.resize(size);
                patch.output.resize(size);
            },
            16);

        auto apply = [&](const ComplexVector &input) {
            detail::parallel(
                int(patches.size()), workers,
                [&](int index) {
                    auto &patch = patches[index];
                    for (size_t j = 0; j < patch.indices.size(); ++j)
                        patch.input[j] = input[patch.indices[j]];
                    patch.output.noalias() = patch.inverse * patch.input;
                },
                512);
            ComplexVector output = ComplexVector::Zero(n);
            for (const auto &patch : patches)
                for (size_t j = 0; j < patch.indices.size(); ++j)
                    output[patch.indices[j]] += patch.output[j];
            return output;
        };

        const bool flexible = method == "fgmres";
        const int steps = std::min({n, limit, restart});
        if (std::int64_t(n) * (steps + 1) >
            std::numeric_limits<std::ptrdiff_t>::max() / std::int64_t(sizeof(Complex)))
            throw std::invalid_argument("Maxwell basis too large");
        ComplexMatrix basis(n, steps + 1), directions(n, flexible ? steps : 0), h(steps + 1, steps);
        std::vector<Eigen::JacobiRotation<Complex>> rotations(steps);
        ComplexVector residual = rhs;
        while (iterations < limit && history.back() > tolerance) {
            const int cycle = std::min(steps, limit - iterations);
            ComplexVector target = ComplexVector::Zero(cycle + 1);
            target[0] = residual.stableNorm();
            basis.col(0) = residual / target[0];
            int used = 0;
            for (int j = 0; j < cycle; ++j) {
                ComplexVector direction = apply(basis.col(j));
                ComplexVector next = multiply(direction);
                if (flexible) {
                    // A second Schwarz sweep with a direction-dependent
                    // least-squares damping. FGMRES retains the resulting Z.
                    const double scale = next.squaredNorm();
                    if (scale > 0) {
                        const Complex damping = next.dot(basis.col(j)) / scale;
                        ComplexVector correction = apply(basis.col(j) - damping * next);
                        direction = damping * direction + correction;
                        next = multiply(direction);
                    }
                    directions.col(j) = direction;
                }
                const double original = next.norm();
                for (int i = 0; i <= j; ++i) {
                    h(i, j) = basis.col(i).dot(next);
                    next.noalias() -= h(i, j) * basis.col(i);
                }
                if (next.norm() < 0.5 * original)
                    for (int i = 0; i <= j; ++i) {
                        const Complex projection = basis.col(i).dot(next);
                        h(i, j) += projection;
                        next.noalias() -= projection * basis.col(i);
                    }
                const double length = next.norm();
                h(j + 1, j) = length;
                for (int i = 0; i < j; ++i)
                    h.col(j).applyOnTheLeft(i, i + 1, rotations[i].adjoint());
                rotations[j].makeGivens(h(j, j), h(j + 1, j));
                h.col(j).applyOnTheLeft(j, j + 1, rotations[j].adjoint());
                target.applyOnTheLeft(j, j + 1, rotations[j].adjoint());
                ++iterations;
                used = j + 1;
                if (std::abs(target[j + 1]) <= tolerance * norm ||
                    length <= std::numeric_limits<double>::epsilon() * original)
                    break;
                basis.col(j + 1) = next / length;
            }
            ComplexVector weights =
                h.topLeftCorner(used, used).triangularView<Eigen::Upper>().solve(target.head(used));
            if (!weights.allFinite())
                break;
            if (flexible)
                solution.noalias() += directions.leftCols(used) * weights;
            else
                solution += apply(basis.leftCols(used) * weights);
            residual = rhs - multiply(solution);
            history.push_back(residual.stableNorm() / norm);
            if (!std::isfinite(history.back()))
                break;
        }
        if (!elementwise && fallback && !(history.back() <= tolerance))
            method = "direct";
    }
    if (method == "direct") {
        solution = solve_sparse(ComplexSparse(matrix), ComplexMatrix(rhs));
        history.push_back((rhs - multiply(solution)).stableNorm() / norm);
    }
    if (!(history.back() <= tolerance) || !solution.allFinite()) {
        std::ostringstream message;
        message << "Maxwell " << method << " solve missed tolerance " << tolerance
                << " (relative residual " << history.back() << ", " << iterations << " iterations). "
                << (method == "direct" ? "Check boundary constraints and mesh quality."
                                       : "Check mesh quality or use direct LU if memory permits.");
        throw ConvergenceError(message.str());
    }

    return {std::move(solution), std::move(history), iterations, method};
}
} // namespace optifem
