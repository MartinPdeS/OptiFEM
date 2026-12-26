#include "maxwell.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace optifem;

int main() {
    // The PML mass term is complex symmetric, without conjugation.
    const Points gradients = (Points(1, 12) << -1, -1, -1, 1, 0, 0, 0, 1, 0, 0, 0, 1).finished();
    for (int order : {1, 2}) {
        auto [local, load] = maxwell_elements(gradients.replicate(1024, 1), Points3C::Ones(1024, 3),
                                              Points3C::Constant(1024, 3, Complex(0, 1)), Points3C::Ones(1024, 1),
                                              ComplexVector::Unit(3, 0), Points::Constant(1, 4, 0.25),
                                              Vector::Ones(1), order, 2);
        if (std::abs(local(1023, 0) - Complex(8, -0.375)) > 1e-12 ||
            std::abs(load(1023, 0) - 0.5) > 1e-12 || load.cols() != (order == 1 ? 6 : 20))
            throw std::runtime_error("Incorrect tetrahedral Maxwell element");
    }

    // The tiny diagonal has a weak load. Check its coefficient as well as the residual.
    Points3C block = Points3C::Zero(1, 36);
    ComplexVector expected(6), load(6);
    for (int i = 0; i < 6; ++i) {
        block(0, 7 * i) = i == 0 ? Complex(1e-8, 0) : Complex(i + 1, -0.5);
        expected[i] = Complex(1, i);
        load[i] = block(0, 7 * i) * expected[i];
    }
    const Cells vertices = (Cells(1, 4) << 0, 1, 2, 3).finished();
    const Cells numbering = (Cells(1, 6) << 0, 1, 2, 3, 4, 5).finished();
    const auto topology = tetra_edges(vertices);
    if (topology.first.rows() != 6 || topology.second != numbering)
        throw std::runtime_error("Incorrect Maxwell edge ordering");
    for (const auto &method : {"direct", "iterative", "fgmres", "matrix_free"}) {
        const auto result = solve_edges(block, vertices, numbering, load, method, 1e-12, 32, 4, 1, false);
        if (!std::get<0>(result).isApprox(expected, 1e-8) || std::get<1>(result).back() > 1e-12)
            throw std::runtime_error("Incorrect Maxwell edge coefficients");
    }

    // All lengths are SI. No Python headers or runtime are needed.
    const auto box = Space::box({0.002, 0.004, 0.003}, {5, 4, 3});
    const auto cells = box.cells().rows();
    const auto faces = box.facets().rows();
    DiffusionSolver solver(box, Vector::Constant(cells, 0.0004), Vector::Constant(cells, 20),
                           Vector::Zero(faces));
    const Matrix sources = Vector::Constant(cells, 500);
    const auto fluence = solver.solve({}, sources);
    if ((fluence.array() - 25).abs().maxCoeff() > 1e-10)
        throw std::runtime_error("Constant-source diffusion failed");
    if (std::abs(box.boundary_measures().sum() - 52e-6) > 1e-15)
        throw std::runtime_error("Incorrect surface area");

    const auto quadratic = box.quadratic();
    {
        const auto nodes = quadratic.points().rows();
        Eigen::VectorXi fixed = Eigen::VectorXi::Zero(nodes);
        Vector expected = quadratic.points().col(0) * 500;
        for (int i = 0; i < nodes; ++i)
            fixed[i] = expected[i] == 0 || expected[i] == 1;
        auto [values, reactions, gradient, mean, energy] =
            Space(quadratic).steady(Vector::Ones(cells), Vector::Zero(cells), Vector::Zero(faces),
                                    Vector::Zero(faces), fixed, expected, 2);
        if (!values.isApprox(expected, 1e-11) || (gradient.col(0).array() - 500).abs().maxCoeff() > 1e-7 ||
            (energy.array() - 250000).abs().maxCoeff() > 1e-4 || std::abs(reactions.sum()) > 1e-12)
            throw std::runtime_error("Incorrect DC potential or dissipation");
        try {
            quadratic.steady(Vector(), Vector::Zero(cells), Vector::Zero(faces), Vector::Zero(faces),
                             fixed, expected);
            throw std::runtime_error("Accepted missing conductivity");
        } catch (const std::invalid_argument &) {
        }
    }
    for (const auto &preconditioner : {"jacobi", "incomplete_cholesky", "amg"}) {
        DiffusionSolver iterative(quadratic, Vector::Constant(cells, 0.0004), Vector::Constant(cells, 20),
                                  Vector::Zero(faces), "cg", preconditioner, 1e-11, 500, 3);
        auto [values, iterations, residuals] = iterative.solve_with_info({}, sources.replicate(1, 3));
        if (quadratic.cells().cols() != 10 || quadratic.facets().cols() != 6 ||
            (values.array() - 25).abs().maxCoeff() > 1e-7 || iterations[0] < 1 || residuals[0] > 1e-11)
            throw std::runtime_error("Quadratic diffusion or preconditioning failed");
    }

    const auto parallel = Space::box({1, 1, 1}, {6, 6, 6}).quadratic();
    const AssemblyPlan plan(parallel, 2);
    const auto unit = Vector::Ones(parallel.cells().rows()).eval();
    const auto leak = Vector::Constant(parallel.facets().rows(), 0.25).eval();
    const Matrix trial_fields = Matrix::Random(parallel.points().rows(), 2);
    const Sparse assembled = plan.assemble(unit, unit, leak, 2);
    if (!parallel.apply(trial_fields, unit, unit, leak, 2).isApprox(assembled * trial_fields, 1e-12))
        throw std::runtime_error("Matrix-free action disagrees with assembled operator");

    const ComplexVector weights = ComplexVector::Constant(parallel.cells().rows(), Complex(1., 2.));
    const auto mass_complex = parallel.complex_mass(weights, 3);
    if ((mass_complex - parallel.complex_mass(weights, 1)).norm() != 0 ||
        std::abs(mass_complex.sum() - Complex(1., 2.)) > 1e-10)
        throw std::runtime_error("Complex parallel assembly failed");
    const auto system = quadratic.complex_mass(ComplexVector::Constant(cells, Complex(2., -1.)), 2);
    const ComplexMatrix input = ComplexMatrix::Constant(system.rows(), 1, Complex(1., 2.));
    if (!solve_sparse(system, ComplexMatrix(system * input)).isApprox(input, 1e-11))
        throw std::runtime_error("Complex sparse solve failed");

    Sample pair({3, 2, 2});
    pair.add_sphere("left", {1.1, 0.7, 1.0}, 0.45);
    pair.add_sphere("right", {1.82, 1.24, 1.0}, 0.35);
    const auto coarse_count = pair.mesh(0.35).cells().rows();
    pair.feature_sizing(3, 0.0);
    const auto resolved = pair.mesh(0.35, 2);
    if (resolved.cells().rows() <= coarse_count || std::abs(resolved.measures().sum() - 12) > 1e-10 ||
        std::abs(resolved.boundary_measures().sum() - 32) > 1e-10)
        throw std::runtime_error("Incorrect curved gap refinement");

    Sample column({2, 2, 2}, {-1, -1, -1});
    column.add_footprint("core", {-0.42, -0.57, -0.31}, {0.58, 0.43, 0.49}, {});
    std::vector<int> masks;
    auto cylinder = column.mesh({0.25, 0.25, 0.25}, 2, 2, 10000, &masks, {-0.31, 0.49});
    if (masks.size() != size_t(cylinder.cells().rows()) || cylinder.quality().minCoeff() <= 0 ||
        std::abs(cylinder.measures().sum() - 8) > 1e-10)
        throw std::runtime_error("Invalid optimized cylinder");

    const Points corners = (Points(4, 2) << 0, 0, 1, 0, 1, 1, 0, 0.25).finished();
    const Cells diagonal_cells = (Cells(2, 3) << 0, 1, 2, 0, 2, 3).finished();
    Space skew(corners, diagonal_cells);
    if (skew.optimized(1).quality().minCoeff() <= skew.quality().minCoeff())
        throw std::runtime_error("No improvement after diagonal exchange");

    Sample sample({2, 2, 2});
    sample.add_layer("layer", 1);
    sample.add_sphere("sphere", {1, 1, 1}, 0.8);
    auto tissue = sample.mesh(0.5);
    if (tissue.region_names().at(2) != "sphere" || tissue.cell_labels().maxCoeff() != 2 ||
        tissue.face_indices("z_min").size() == 0 || std::abs(tissue.measures().sum() - 8) > 1e-12 ||
        std::abs(tissue.boundary_measures().sum() - 24) > 1e-12)
        throw std::runtime_error("Incorrect sample mesh");

    sample.refine_interface("sphere", 0.15, 0.02, 0.1);
    sample.refine_point({0, 0, 0}, 0.1, 0.1, 0.3);
    auto local = sample.mesh(0.5, 2, 1);
    auto refined = local.refine(Eigen::VectorXi::Zero(1));
    if (refined.parents().size() != refined.cells().rows() || refined.quality().minCoeff() <= 0 ||
        std::abs(refined.measures().sum() - 8) > 1e-11 ||
        std::abs(refined.boundary_measures().sum() - 24) > 1e-11)
        throw std::runtime_error("Adaptive topology failed");
    auto residual =
        box.indicators(fluence.col(0), Vector::Constant(cells, 0.0004), Vector::Constant(cells, 20),
                       sources.col(0), Vector::Zero(faces), Vector::Zero(faces));
    if (residual.first.norm() > 1e-15)
        throw std::runtime_error("Constant residual failed");
    {
        Points points(3, 2);
        points << 0., 0., 1., 0., 0., 1.;
        Cells triangle(1, 3);
        triangle << 0, 1, 2;
        Space wedge(points, triangle);
        MaxwellPlan periodic(wedge, 2, false, false, {{0, 0}, {1, 2}});
        if (periodic.rotation_pairs().size() != 4)
            throw std::runtime_error("Missing cyclic traces");
        try {
            MaxwellPlan invalid(wedge, 1, false, false, {{0, 0}, {-1, 2}});
            throw std::runtime_error("Accepted invalid seam");
        } catch (const std::invalid_argument &) {
        }
    }
    constexpr double radius = 4.1e-6;
    {
        const MaxwellPlan plan(Space::fiber(radius, 8 * radius, 3, 1), 2);
        const auto count = Space::fiber(radius, 8 * radius, 3, 1).cells().rows();
        const auto material = ComplexMatrix::Ones(count, 3);
        auto [left, right] = plan.assemble(4e6, material, material);
        if (left.rows() != plan.size() || !left.nonZeros() || !right.nonZeros() ||
            std::abs(plan.weights().sum() - 1) > 1e-12)
            throw std::runtime_error("Invalid vector operators");
        ComplexMatrix full = ComplexMatrix::Zero(count, 9);
        full.col(0).setOnes();
        full.col(4).setOnes();
        full.col(8).setOnes();
        full.col(2).setConstant(Complex(0.1, 0.02));
        const auto tensor = plan.tensor(4e6, full, material, 1);
        const auto duplicate = MaxwellPlan(plan).tensor(4e6, full, material, 2);
        if (tensor.first.rows() != plan.size() + static_cast<int>(plan.transverse_indices().size()) ||
            (tensor.first - duplicate.first).norm() || (tensor.second - duplicate.second).norm())
            throw std::runtime_error("Invalid parallel tensor assembly");
        try {
            plan.tensor(4e6, ComplexMatrix(), material, 1);
            throw std::runtime_error("Accepted missing permittivity tensors");
        } catch (const std::invalid_argument &) {
        }
        auto fields = plan.fields(4e6, material, ComplexVector::Ones(1), ComplexMatrix::Ones(plan.size(), 1));
        if (fields.first.rows() != 21 * count || !fields.second.allFinite())
            throw std::runtime_error("Invalid reconstructed fields");
        try {
            plan.assemble(4e6, material, ComplexMatrix());
            throw std::runtime_error("Accepted missing magnetic tensors");
        } catch (const std::invalid_argument &) {
        }
    }
    {
        const auto curved = Space::fiber(radius, 8 * radius, 3, 2);
        const MaxwellPlan fitted(curved, 2);
        const auto weights = fitted.cell_weights();
        if (weights.rows() != 12 || weights.cols() != curved.cells().rows() ||
            (weights.colwise().sum().array() - 1).abs().maxCoeff() > 1e-12 ||
            (fitted.interpolation().rowwise().sum().array() - 1).abs().maxCoeff() > 1e-12)
            throw std::runtime_error("Invalid curved quadrature");
        const auto sample_count = curved.cells().rows() * (weights.rows() + 1);
        ComplexMatrix tensor = ComplexMatrix::Ones(sample_count, 3);
        tensor.col(2).setConstant(Complex(1., 0.001));
        const auto operators = fitted.assemble(4e6, tensor, tensor);
        const auto threaded = fitted.assemble(4e6, tensor, tensor, 4);
        if ((operators.first - threaded.first).norm() != 0 ||
            (operators.second - threaded.second).norm() != 0)
            throw std::runtime_error("Threaded vector assembly changed a matrix entry");
        if (!operators.first.coeffs().allFinite() || !operators.second.coeffs().allFinite())
            throw std::runtime_error("Nonfinite curved assembly");
    }
    auto mesh = Space::fiber(radius, 8 * radius, 8, 2);
    Vector index(mesh.cells().rows());
    for (int t = 0; t < index.size(); ++t) {
        bool core = true;
        for (int j = 0; j < 3; ++j)
            core &= mesh.points().row(mesh.cells()(t, j)).norm() <= radius * (1 + 1e-12);
        index[t] = core ? 1.450794341054928 : 1.444023621703261;
    }
    const auto [indices, fields] = mesh.modes(1550e-9, index, 2);
    if (std::abs(indices[0] - 1.447490504877299) > 5e-8)
        throw std::runtime_error("LP01 accuracy regression");
    const auto mass = mesh.mass(Vector::Ones(index.size()));
    const Matrix gram = fields.transpose() * mass * fields;
    if (!gram.isApprox(Matrix::Identity(2, 2), 1e-10))
        throw std::runtime_error("Mode normalization failed");
    std::cout.precision(12);
    std::cout << "Fluence " << fluence(0, 0) << " W/m^2, LP01 n_eff " << indices[0] << '\n';
}
