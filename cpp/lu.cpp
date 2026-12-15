#include "optifem.hpp"
#include <Eigen/SparseLU>
#include <stdexcept>
#include <memory>

namespace optifem {
namespace {
template <class Operator, class Dense> SparseFactors<Dense> make_factors(const Operator &matrix) {
    if (matrix.rows() != matrix.cols() || matrix.rows() == 0)
        throw std::invalid_argument("Expected a nonempty square matrix");
    // A zero column makes the matrix singular. Eigen 3.4 can loop in
    // SparseLU's workspace allocation when there are no stored entries.
    for (int col = 0; col < matrix.outerSize(); ++col) {
        bool nonzero = false;
        for (typename Operator::InnerIterator entry(matrix, col); entry; ++entry) {
            if (!Eigen::numext::isfinite(entry.value()))
                throw std::invalid_argument("Nonfinite matrix entry");
            nonzero |= entry.value() != typename Operator::Scalar{};
        }
        if (!nonzero)
            throw std::runtime_error("Singular matrix with a zero column");
    }
    auto factor = std::make_shared<Eigen::SparseLU<Operator>>();
    factor->compute(matrix);
    if (factor->info() != Eigen::Success)
        throw std::runtime_error("Sparse LU factorization failed. Check for a singular matrix.");
    return {[factor](const Dense &rhs) -> Dense {
        if (rhs.rows() != factor->rows() || rhs.cols() == 0 || !rhs.allFinite())
            throw std::invalid_argument("Expected finite right-hand sides matching the matrix");
        Dense result = factor->solve(rhs);
        if (!result.allFinite())
            throw std::runtime_error("Nonfinite sparse LU solution");
        return result;
    }};
}
} // namespace
SparseFactors<Matrix> factorize(const Sparse &matrix) {
    return make_factors<Sparse, Matrix>(matrix);
}
SparseFactors<ComplexMatrix> factorize(const ComplexSparse &matrix) {
    return make_factors<ComplexSparse, ComplexMatrix>(matrix);
}
Matrix solve_sparse(const Sparse &matrix, const Matrix &rhs) {
    return factorize(matrix).solve(rhs);
}
ComplexMatrix solve_sparse(const ComplexSparse &matrix, const ComplexMatrix &rhs) {
    return factorize(matrix).solve(rhs);
}
} // namespace optifem
