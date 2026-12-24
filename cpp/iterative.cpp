#include "adapt.hpp"
#include <algorithm>
#include <stdexcept>

namespace optifem {
namespace {
// Pair each unassigned node with its strongest available neighbour.
// Piecewise constant prolongation gives a Galerkin coarse operator.
using Cycle = std::function<Vector(const Vector &)>;
Cycle hierarchy(const Sparse &a) {
    const int n = a.rows();
    Vector diagonal = a.diagonal();
    if (diagonal.minCoeff() <= 0)
        throw std::invalid_argument("AMG requires a positive diagonal");
    Eigen::VectorXi group = Eigen::VectorXi::Constant(n, -1);
    int count = 0;
    for (int i = 0; i < n; ++i) {
        if (group[i] >= 0)
            continue;
        int partner = -1;
        double best = 0;
        for (Sparse::InnerIterator edge(a, i); edge; ++edge) {
            const int j = edge.row();
            const double weight = std::abs(edge.value()) / std::sqrt(diagonal[j]);
            if (i != j && group[j] < 0 && weight > best) {
                best = weight;
                partner = j;
            }
        }
        if (partner >= 0)
            group[partner] = count;
        group[i] = count++;
    }
    if (n <= 48 || count > 0.9 * n) {
        auto factor = std::make_shared<Eigen::SimplicialLDLT<Sparse>>(a);
        if (factor->info() != Eigen::Success || !(factor->vectorD().minCoeff() > 0))
            throw std::runtime_error("AMG coarse system is not positive definite");
        return [factor](const Vector &b) -> Vector { return factor->solve(b); };
    }
    Sparse prolong(n, count);
    Eigen::VectorXi capacity = Eigen::VectorXi::Zero(count);
    for (int i = 0; i < n; ++i)
        ++capacity[group[i]];
    prolong.reserve(capacity);
    for (int i = 0; i < n; ++i)
        prolong.insert(i, group[i]) = 1;
    prolong.makeCompressed();
    Cycle coarse = hierarchy(prolong.transpose() * (a * prolong));
    // Bound the Jacobi relaxation by the infinity norm of D^-1 A.
    Vector sums = a.cwiseAbs() * Vector::Ones(n);
    Vector weight = (1.3 / sums.cwiseQuotient(diagonal).maxCoeff()) * diagonal.cwiseInverse();
    return [a, prolong = std::move(prolong), coarse = std::move(coarse), weight](const Vector &b) {
        Vector x = weight.cwiseProduct(b);
        x += prolong * coarse(prolong.transpose() * (b - a * x));
        Vector residual = b - a * x;
        x += weight.cwiseProduct(residual);
        return x;
    };
}

void check_symmetric(const Sparse &a) {
    if (!a.rows() || a.rows() != a.cols() || !a.coeffs().allFinite() ||
        !a.isApprox(Sparse(a.transpose()), 1e-12))
        throw std::invalid_argument("Expected a finite symmetric matrix");
}
} // namespace

SymmetricSolver::SymmetricSolver(Sparse system, const std::string &method, const std::string &preconditioner,
                                 double tolerance, int max_iterations, int workers)
    : preconditioner_(preconditioner), tolerance_(tolerance), max_iterations_(max_iterations),
      workers_(workers) {
    if (workers < 1 || workers > 64)
        throw std::invalid_argument("workers must be between 1 and 64");
    if (method != "direct" && method != "cg")
        throw std::invalid_argument("method must be direct or cg");
    if (preconditioner_ == "auto")
        preconditioner_ = method == "cg" ? "jacobi" : "none";
    if (preconditioner_ != "jacobi" && preconditioner_ != "incomplete_cholesky" && preconditioner_ != "amg" &&
        preconditioner_ != "none")
        throw std::invalid_argument("Unknown preconditioner");
    if (method == "direct" && preconditioner_ != "none")
        throw std::invalid_argument("Preconditioning requires method='cg'");
    if (!(tolerance > 0 && tolerance < 1) || max_iterations < 0)
        throw std::invalid_argument("Invalid CG controls");
    check_symmetric(system);
    direct_ = method == "direct";
    if (method == "direct") {
        factor_.compute(system);
        if (factor_.info() != Eigen::Success || !factor_.vectorD().allFinite() ||
            factor_.vectorD().minCoeff() <= 0)
            throw std::runtime_error("Matrix is not positive definite");
        system_.swap(system);
        return;
    }
    system_.swap(system);
    if (max_iterations_ == 0)
        max_iterations_ = std::max<int>(100, system_.rows());
    if (preconditioner_ == "amg") {
        cycle_ = hierarchy(system_);
    } else if (preconditioner_ == "jacobi") {
        inverse_diagonal_ = system_.diagonal().cwiseInverse();
        if (!inverse_diagonal_.allFinite() || inverse_diagonal_.minCoeff() <= 0)
            throw std::runtime_error("Invalid Jacobi diagonal");
    } else if (preconditioner_ == "incomplete_cholesky") {
        incomplete_.compute(system_);
        if (incomplete_.info() != Eigen::Success)
            throw std::runtime_error("Incomplete Cholesky setup failed");
    }
}

void SymmetricSolver::refactor(const Sparse &system) {
    check_symmetric(system);
    if (!direct_ || factor_.rows() != system.rows() || system_.nonZeros() != system.nonZeros() ||
        !std::equal(system_.outerIndexPtr(), system_.outerIndexPtr() + system_.cols() + 1,
                    system.outerIndexPtr()) ||
        !std::equal(system_.innerIndexPtr(), system_.innerIndexPtr() + system_.nonZeros(),
                    system.innerIndexPtr()))
        throw std::invalid_argument("Refactor requires direct LDLT and identical sparsity");
    valid_ = false;
    factor_.factorize(system);
    if (factor_.info() != Eigen::Success || !factor_.vectorD().allFinite() ||
        factor_.vectorD().minCoeff() <= 0)
        throw std::runtime_error("Matrix is not positive definite");
    valid_ = true;
}

SymmetricSolver::Report SymmetricSolver::solve(const Matrix &rhs, const Matrix &initial) const {
    const auto columns = rhs.cols();
    if (!valid_ || !columns || rhs.rows() != system_.rows() || !rhs.allFinite() ||
        (initial.size() &&
         (initial.rows() != rhs.rows() || initial.cols() != columns || !initial.allFinite())))
        throw std::invalid_argument("Invalid factor, load or initial guess");
    Matrix result;
    Eigen::VectorXi iterations;
    Vector relative;
    if (direct_)
        result = factor_.solve(rhs);
    else {
        // Only the operator and preconditioner are retained. The work vectors
        // and diagnostics belong to this call, including concurrent solves.
        result = initial.size() ? initial : Matrix::Zero(rhs.rows(), columns).eval();
        iterations = Eigen::VectorXi::Zero(columns);
        relative = Vector::Zero(columns);
        if (columns > std::numeric_limits<int>::max())
            throw std::length_error("Too many source columns");
        // Workers share read-only factors and own disjoint columns and Krylov vectors.
        detail::parallel(static_cast<int>(columns), workers_, [&](int col) {
            const auto b = rhs.col(col);
            auto x = result.col(col);
            const double norm = b.stableNorm();
            if (norm == 0) {
                x.setZero();
                return;
            }
            Vector residual = b, direction, preconditioned, product;
            if (initial.size()) {
                residual -= system_ * x;
                relative[col] = residual.stableNorm() / norm;
                if (relative[col] <= tolerance_)
                    return;
            }
            double previous = 0;
            bool converged = false;
            for (int step = 0; step < max_iterations_; ++step) {
                if (cycle_)
                    preconditioned = cycle_(residual);
                else if (preconditioner_ == "jacobi")
                    preconditioned = inverse_diagonal_.cwiseProduct(residual);
                else if (preconditioner_ == "incomplete_cholesky")
                    preconditioned = incomplete_.solve(residual);
                else
                    preconditioned = residual;
                const double rho = residual.dot(preconditioned);
                if (previous == 0)
                    direction = preconditioned;
                else
                    direction = preconditioned + (rho / previous) * direction;
                product.noalias() = system_ * direction;
                const double curvature = direction.dot(product);
                if (!(rho > 0 && curvature > 0 && std::isfinite(rho) && std::isfinite(curvature)))
                    throw std::runtime_error("CG breakdown: check scaling and positive definiteness");
                const double alpha = rho / curvature;
                x += alpha * direction;
                residual -= alpha * product;
                previous = rho;
                iterations[col] = step + 1;
                if (residual.stableNorm() <= tolerance_ * norm || step + 1 == max_iterations_) {
                    // Recursive residuals can drift. Restart if the explicitly
                    // recomputed residual disagrees with the stopping test.
                    residual = b - system_ * x;
                    relative[col] = residual.stableNorm() / norm;
                    if (relative[col] <= tolerance_) {
                        converged = true;
                        break;
                    }
                    previous = 0;
                }
            }
            if (!converged)
                throw std::runtime_error("CG did not converge for source column " + std::to_string(col) +
                                         " after " + std::to_string(max_iterations_) + " iterations");
        }, 1);
    }
    if (!result.allFinite())
        throw std::runtime_error("Nonfinite diffusion solution");
    return {std::move(result), std::move(iterations), std::move(relative)};
}

} // namespace optifem
