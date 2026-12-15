#include "adapt.hpp"
#include <Spectra/MatOp/SparseSymMatProd.h>
#include <Spectra/SymGEigsShiftSolver.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace optifem {
namespace {
void validate(const Vector &v, Eigen::Index n) {
    if (v.size() != n || !v.allFinite())
        throw std::invalid_argument("Invalid coefficient vector");
}

Sparse loads(int size, const Cells &nodes, const Vector &measures, int workers) {
    // Each load column belongs to one cell or facet. Omit the zero
    // vertex weights of six-node boundary faces.
    const int first = nodes.cols() == 6 ? 3 : 0;
    const int width = nodes.cols() - first;
    Sparse result(size, nodes.rows());
    result.resizeNonZeros(nodes.rows() * width);
    int *offsets = result.outerIndexPtr(), *rows = result.innerIndexPtr();
    double *values = result.valuePtr();
    detail::parallel(nodes.rows(), workers, [&](int t) {
        std::array<std::pair<int, double>, 10> column;
        for (int i = 0; i < width; ++i) {
            const double weight = width == 10 ? (i < 4 ? -0.05 : 0.2) : 1. / width;
            column[i] = {int(nodes(t, i + first)), measures[t] * weight};
        }
        std::sort(column.begin(), column.begin() + width);
        offsets[t] = t * width;
        for (int i = 0; i < width; ++i) {
            rows[t * width + i] = column[i].first;
            values[t * width + i] = column[i].second;
        }
    });
    offsets[nodes.rows()] = nodes.rows() * width;
    return result;
}

void require_positive(const Eigen::SimplicialLDLT<Sparse> &factor) {
    if (factor.info() != Eigen::Success || !factor.vectorD().allFinite() || factor.vectorD().minCoeff() <= 0)
        throw std::runtime_error("Sparse factorization failed: matrix is not positive definite");
}

// A = M(n²) - K/k0². At sigma = max(n²), sigma*M-A is positive
// definite on interior vertices. Form the contrast before assembly to
// avoid subtracting two nearly equal assembled mass matrices.
class ShiftInverse {
    Eigen::SimplicialLDLT<Sparse> factor_;
    const double shift_;

  public:
    using Scalar = double;
    ShiftInverse(const Sparse &positive, double shift) : factor_(positive), shift_(shift) {
        require_positive(factor_);
    }
    Eigen::Index rows() const { return factor_.rows(); }
    Eigen::Index cols() const { return factor_.cols(); }
    void set_shift(double shift) {
        if (shift != shift_)
            throw std::invalid_argument("Inconsistent spectral shift");
    }
    void perform_op(const double *x, double *y) const {
        Eigen::Map<Vector> out(y, rows());
        out = -factor_.solve(Eigen::Map<const Vector>(x, rows()));
    }
};
} // namespace

DiffusionSolver::DiffusionSolver(const Space &space, const Vector &diffusion, const Vector &absorption,
                                 const Vector &leakage, const std::string &method,
                                 const std::string &preconditioner, double tolerance, int max_iterations,
                                 int workers)
    : preconditioner_(preconditioner), tolerance_(tolerance), max_iterations_(max_iterations) {
    if (method != "direct" && method != "cg")
        throw std::invalid_argument("method must be direct or cg");
    if (preconditioner_ == "auto")
        preconditioner_ = method == "cg" ? "jacobi" : "none";
    if (preconditioner_ != "jacobi" && preconditioner_ != "incomplete_cholesky" && preconditioner_ != "none")
        throw std::invalid_argument("Unknown preconditioner");
    if (method == "direct" && preconditioner_ != "none")
        throw std::invalid_argument("Preconditioning requires method='cg'");
    if (!(tolerance > 0 && tolerance < 1) || max_iterations < 0)
        throw std::invalid_argument("Invalid CG controls");
    if (space.points().cols() != 3)
        throw std::invalid_argument("Diffusion requires a 3D space");
    validate(diffusion, space.cells().rows());
    validate(absorption, space.cells().rows());
    validate(leakage, space.facets().rows());
    if ((diffusion.array() <= 0).any() || (absorption.array() < 0).any() || (leakage.array() < 0).any())
        throw std::invalid_argument("Require positive diffusion and nonnegative absorption and leakage");
    const int n = space.points().rows();
    boundary_load_ = loads(n, space.facets(), space.boundary_measures(), workers);
    volume_load_ = loads(n, space.cells(), space.measures(), workers);
    // Propagate the anchored nodes through cell adjacency. A disconnected
    // unanchored component has a constant null mode even if other parts absorb.
    const Vector losses = boundary_load_.cwiseAbs() * leakage + volume_load_.cwiseAbs() * absorption;
    std::vector<bool> visited(n);
    std::vector<int> stack;
    for (int i = 0; i < n; ++i)
        if (losses[i] > 0) {
            visited[i] = true;
            stack.push_back(i);
        }
    if (stack.empty())
        throw std::invalid_argument("Pure Neumann diffusion needs absorption or leakage");
    if (stack.size() != static_cast<size_t>(n)) {
        const Sparse incident = volume_load_.transpose();
        while (!stack.empty()) {
            const int node = stack.back();
            stack.pop_back();
            for (Sparse::InnerIterator cell(incident, node); cell; ++cell)
                for (Sparse::InnerIterator other(volume_load_, cell.row()); other; ++other)
                    if (!visited[other.row()]) {
                        visited[other.row()] = true;
                        stack.push_back(other.row());
                    }
        }
        if (std::find(visited.begin(), visited.end(), false) != visited.end())
            throw std::invalid_argument("Every component needs absorption or leakage");
    }
    Sparse system = space.stiffness(diffusion, workers) + space.mass(absorption, workers) +
                    space.boundary_mass(leakage, workers);
    if (method == "direct") {
        factor_.compute(system);
        require_positive(factor_);
        return;
    }
    system_.swap(system);
    if (max_iterations_ == 0)
        max_iterations_ = std::max(100, n);
    if (preconditioner_ == "jacobi") {
        inverse_diagonal_ = system_.diagonal().cwiseInverse();
        if (!inverse_diagonal_.allFinite() || inverse_diagonal_.minCoeff() <= 0)
            throw std::runtime_error("Invalid Jacobi diagonal");
    } else if (preconditioner_ == "incomplete_cholesky") {
        incomplete_.compute(system_);
        if (incomplete_.info() != Eigen::Success)
            throw std::runtime_error("Incomplete Cholesky setup failed");
    }
}

Matrix DiffusionSolver::solve(const Matrix &boundary, const Matrix &volume) const {
    return std::get<0>(solve_with_info(boundary, volume));
}

DiffusionSolver::Report DiffusionSolver::solve_with_info(const Matrix &boundary, const Matrix &volume) const {
    const auto columns = std::max(boundary.cols(), volume.cols());
    if (!columns)
        throw std::invalid_argument("Provide a boundary_source or volume_source");
    Matrix rhs = Matrix::Zero(volume_load_.rows(), columns);
    auto add = [&](const Sparse &op, const Matrix &source) {
        if (!source.cols() && !source.rows())
            return;
        if (source.rows() != op.cols() || !source.allFinite())
            throw std::invalid_argument("Invalid source values");
        if (source.cols() == columns)
            rhs.noalias() += op * source;
        else if (source.cols() == 1)
            rhs.colwise() += Vector(op * source.col(0));
        else
            throw std::invalid_argument("Source column counts must agree or broadcast from one column");
    };
    add(boundary_load_, boundary);
    add(volume_load_, volume);
    if (!rhs.allFinite())
        throw std::runtime_error("Nonfinite diffusion load");
    Matrix result;
    Eigen::VectorXi iterations;
    Vector relative;
    if (system_.rows() == 0)
        result = factor_.solve(rhs);
    else {
        // Only the operator and preconditioner are retained. The work vectors
        // and diagnostics belong to this call, including concurrent solves.
        result = Matrix::Zero(rhs.rows(), columns);
        iterations = Eigen::VectorXi::Zero(columns);
        relative = Vector::Zero(columns);
        for (Eigen::Index col = 0; col < columns; ++col) {
            const auto b = rhs.col(col);
            auto x = result.col(col);
            const double norm = b.stableNorm();
            if (norm == 0)
                continue;
            Vector residual = b, direction, preconditioned, product;
            double previous = 0;
            bool converged = false;
            for (int step = 0; step < max_iterations_; ++step) {
                if (preconditioner_ == "jacobi")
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
        }
    }
    if (!result.allFinite())
        throw std::runtime_error("Nonfinite diffusion solution");
    return {std::move(result), std::move(iterations), std::move(relative)};
}

std::pair<Vector, Matrix> Space::modes(double wavelength, const Vector &index, int count, int workers) const {
    if (points_.cols() != 2)
        throw std::invalid_argument("Scalar modes require a 2D space");
    validate(index, cells_.rows());
    if (!std::isfinite(wavelength) || wavelength <= 0 || index.minCoeff() <= 0)
        throw std::invalid_argument("Wavelength and refractive indices must be positive");
    std::vector<int> interior(points_.rows(), 0);
    for (Eigen::Index i = 0; i < facets_.size(); ++i)
        interior[facets_.data()[i]] = -1;
    int n = 0;
    for (int &node : interior)
        if (node == 0)
            node = n++;
    if (count < 1 || count >= n)
        throw std::invalid_argument("count must be positive and below the interior node count");

    const double shift = std::pow(index.maxCoeff(), 2);
    const double scale = std::pow(wavelength / (2 * std::acos(-1.0)), 2);
    auto [mass, shifted] =
        detail::mode_operators(cells_, mass_, stiffness_, interior, n, index, shift, scale, workers);
    ShiftInverse inverse(shifted, shift);
    using Product = Spectra::SparseSymMatProd<double>;
    Product product(mass);
    const int subspace = std::min(n, std::max(24, 2 * count + 1));
    Spectra::SymGEigsShiftSolver<ShiftInverse, Product, Spectra::GEigsMode::ShiftInvert> solver(
        inverse, product, count, subspace, shift);
    solver.init();
    if (solver.compute(Spectra::SortRule::LargestMagn, 1000, 1e-12, Spectra::SortRule::LargestAlge) !=
            count ||
        solver.info() != Spectra::CompInfo::Successful)
        throw std::runtime_error("Scalar eigensolver did not converge");
    Vector values = solver.eigenvalues();
    Matrix vectors = solver.eigenvectors();
    if (!values.allFinite() || !vectors.allFinite() || values.minCoeff() <= 0)
        throw std::invalid_argument("Requested modes include nonpropagating solutions");
    Matrix fields = Matrix::Zero(points_.rows(), count);
    for (int i = 0; i < points_.rows(); ++i)
        if (interior[i] >= 0)
            fields.row(i) = vectors.row(interior[i]);
    return {values.cwiseSqrt(), std::move(fields)};
}
} // namespace optifem
