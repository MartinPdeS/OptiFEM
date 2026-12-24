#include "adapt.hpp"
#include <Eigen/LU>
#include <numeric>
#include <stdexcept>

namespace optifem {
// All scratch arrays and sparse factors are local. Only the mesh is borrowed,
// for the duration of this call. Failed validation leaves it unchanged.
std::tuple<Vector, Vector, Matrix, Vector, Vector>
Space::steady(const Vector &coefficient, const Vector &source, const Vector &inward, const Vector &robin,
              const Eigen::VectorXi &fixed, const Vector &prescribed, int workers,
              const std::function<Vector(Sparse, Vector)> &solve, bool skip_assembly) const {
    const int nodes = points_.rows(), count = cells_.rows(), dimension = points_.cols();
    const int width = cells_.cols();
    if (workers < 1 || workers > 64 || coefficient.size() != count || source.size() != count ||
        inward.size() != facets_.rows() || robin.size() != facets_.rows() || fixed.size() != nodes ||
        prescribed.size() != nodes || !coefficient.allFinite() || !source.allFinite() ||
        !inward.allFinite() || !robin.allFinite() || !prescribed.allFinite() || coefficient.minCoeff() <= 0 ||
        (robin.array() < 0).any() || (fixed.array() < 0).any() || (fixed.array() > 1).any())
        throw std::invalid_argument("Invalid steady-state coefficients, loads or constraints");

    // Every connected component needs a reference, even on disconnected meshes.
    std::vector<int> parent(nodes);
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](int i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    for (int t = 0; t < count; ++t)
        for (int i = 1; i < width; ++i)
            parent[root(cells_(t, i))] = root(cells_(t, 0));
    std::vector<bool> anchored(nodes, false);
    for (int i = 0; i < nodes; ++i)
        if (fixed[i])
            anchored[root(i)] = true;
    for (int f = 0; f < facets_.rows(); ++f)
        if (robin[f] > 0)
            anchored[root(facets_(f, 0))] = true;
    for (int i = 0; i < nodes; ++i)
        if (!anchored[root(i)])
            throw std::invalid_argument("Each component requires a Dirichlet value or positive Robin term");

    Sparse system;
    if (!skip_assembly) {
        system = stiffness(coefficient, workers);
        if (robin.any())
            system += boundary_mass(robin, workers);
    } else if (!solve)
        throw std::invalid_argument("An existing solver is required");
    Vector load = Vector::Zero(nodes);
    // Row sums integrate a constant source against each test function,
    // including the nonuniform weights of quadratic elements.
    for (int t = 0; t < count; ++t)
        for (int i = 0; i < width; ++i)
            for (int j = 0; j < width; ++j)
                load[cells_(t, i)] += source[t] * mass_(t, packed(i, j));
    for (int f = 0; f < facets_.rows(); ++f)
        for (int i = 0; i < facets_.cols(); ++i)
            for (int j = 0; j < facets_.cols(); ++j)
                load[facets_(f, i)] += inward[f] * boundary_mass_(f, i * facets_.cols() + j);
    if (!load.allFinite())
        throw std::overflow_error("Nonfinite steady-state load");
    Sparse constrained = system;
    Vector rhs = load;
    if (skip_assembly) {
        Vector lifting = Vector::Zero(nodes);
        for (int i = 0; i < nodes; ++i)
            if (fixed[i])
                lifting[i] = prescribed[i];
        if (lifting.any())
            rhs -= apply(lifting, coefficient, Vector::Zero(count), robin, workers).col(0);
    }
    for (int col = 0; col < constrained.cols(); ++col) {
        for (Sparse::InnerIterator entry(constrained, col); entry; ++entry) {
            const int row = entry.row();
            if (fixed[col] && !fixed[row])
                rhs[row] -= entry.value() * prescribed[col];
            if (fixed[col] || fixed[row])
                entry.valueRef() = row == col ? 1. : 0.;
        }
        if (fixed[col])
            rhs[col] = prescribed[col];
    }
    if (!skip_assembly)
        constrained.prune(0.);
    Vector solution;
    if (solve) {
        // Exclude the identity rows from the residual scale (SI loads can be tiny).
        for (int i = 0; i < nodes; ++i)
            if (fixed[i])
                rhs[i] = 0;
        solution = solve(std::move(constrained), std::move(rhs));
        if (solution.size() != nodes || !solution.allFinite())
            throw std::runtime_error("Invalid steady solution");
        for (int i = 0; i < nodes; ++i)
            if (fixed[i])
                solution[i] = prescribed[i];
    } else {
        solution = solve_sparse(constrained, Matrix(rhs)).col(0);
    }
    Vector balance;
    if (skip_assembly)
        balance = apply(solution, coefficient, Vector::Zero(count), robin, workers).col(0) - load;
    else
        balance = system * solution - load;
    Matrix gradient(count, dimension);
    Vector average(count), squared(count);
    detail::parallel(count, workers, [&](int t) {
        // Evaluate the physical gradient at the reference simplex barycenter.
        Eigen::Vector3d derivative[10] = {};
        derivative[0].setZero();
        for (int d = 0; d < dimension; ++d) {
            derivative[d + 1] = Eigen::Vector3d::Unit(d);
            derivative[0] -= derivative[d + 1];
        }
        if (order() == 2) {
            double barycentric = 1. / (dimension + 1);
            for (int i = dimension + 1; i < width; ++i) {
                const auto &edge = simplex_edges[i - dimension - 1];
                derivative[i] = 4 * barycentric * (derivative[edge[0]] + derivative[edge[1]]);
            }
            for (int i = 0; i <= dimension; ++i)
                derivative[i] *= 4 * barycentric - 1;
        }
        Eigen::Matrix3d jacobian = Eigen::Matrix3d::Zero();
        if (dimension == 2)
            jacobian(2, 2) = 1;
        Eigen::Vector3d local = Eigen::Vector3d::Zero();
        const int base = cells_(t, 0);
        double mean = 0, energy = 0;
        for (int i = 0; i < width; ++i) {
            int node = cells_(t, i);
            double delta = solution[node] - solution[base];
            local += derivative[i] * delta;
            for (int d = 0; d < dimension; ++d)
                jacobian.col(d) += derivative[i] * (points_(node, d) - points_(base, d));
            for (int j = 0; j < width; ++j) {
                mean += solution[node] * mass_(t, packed(i, j));
                energy += delta * (solution[cells_(t, j)] - solution[base]) * stiffness_(t, packed(i, j));
            }
        }
        gradient.row(t) = (jacobian.inverse() * local).head(dimension).transpose();
        average[t] = mean / measures_[t];
        squared[t] = std::max(energy / measures_[t], 0.);
    });
    if (!gradient.allFinite() || !average.allFinite() || !squared.allFinite() || !balance.allFinite())
        throw std::overflow_error("Nonfinite steady-state field");
    return {std::move(solution), std::move(balance), std::move(gradient), std::move(average),
            std::move(squared)};
}
} // namespace optifem
