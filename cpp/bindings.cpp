#include "lattice.hpp"
#include <cstdint>
#include "maxwell.hpp"
#include <pybind11/eigen.h>
#include <pybind11/complex.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstring>
#include <limits>

namespace py = pybind11;
#include "planar.hpp"
using namespace optifem;
using Release = py::call_guard<py::gil_scoped_release>;

// Wrapping the Eigen value avoids pybind11's implicit SciPy sparse caster.
template <class Scalar> struct SparseOperator {
    Eigen::SparseMatrix<Scalar> value;
    explicit SparseOperator(Eigen::SparseMatrix<Scalar> data) : value(std::move(data)) {}
};

template <typename Scalar>
static py::array_t<Scalar> copy_array(const Scalar *values, std::vector<py::ssize_t> shape) {
    py::array_t<Scalar> result(shape);
    if (result.size())
        std::memcpy(result.mutable_data(), values, result.nbytes());
    return result;
}

// Keep the strict low-level buffer interface available for kernel tests.
template <bool quadratic>
static py::tuple elements(py::array_t<double, py::array::c_style> points,
                          py::array_t<std::int64_t, py::array::c_style> cells) {
    if (points.ndim() != 2 || cells.ndim() != 2 || (cells.shape(1) == 6 || cells.shape(1) == 10) != quadratic)
        throw std::invalid_argument("Invalid point or connectivity dimensions");
    if (reinterpret_cast<std::uintptr_t>(points.data()) % alignof(double) ||
        reinterpret_cast<std::uintptr_t>(cells.data()) % alignof(std::int64_t))
        throw std::invalid_argument("Unaligned mesh buffers");
    const auto count = cells.shape(0), width = cells.shape(1);
    Space space(Eigen::Map<const Points>(points.data(), points.shape(0), points.shape(1)),
                Eigen::Map<const Cells>(cells.data(), count, width));
    auto volume = copy_array(space.measures().data(), {count});
    auto stiffness = copy_array(space.local_stiffness().data(), {count, width, width});
    if constexpr (quadratic)
        return py::make_tuple(volume, stiffness,
                              copy_array(space.local_mass().data(), {count, width, width}));
    return py::make_tuple(volume, stiffness);
}

template <class Scalar> void bind_operator(py::module_ &module, const char *name) {
    using Operator = SparseOperator<Scalar>;
    using Dense = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    using Column = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
    auto cls = py::class_<Operator>(module, name);
    using Factors = SparseFactors<Dense>;
    using Indices = Eigen::Matrix<std::int64_t, Eigen::Dynamic, 1>;
    using Storage = Eigen::SparseMatrix<Scalar>;
    py::class_<Factors>(module, (std::string(name) + "Factors").c_str())
        .def("solve", [](const Factors &f, const Dense &rhs) { return f.solve(rhs); }, Release());
    cls.def(
           "factorize", [](const Operator &op) { return factorize(op.value); }, Release())
        .def_static(
            "from_coo",
            [](int size, const Indices &rows, const Indices &cols, const Column &values) {
                if (size <= 0 || size == std::numeric_limits<int>::max() || rows.size() != values.size() ||
                    cols.size() != values.size() || values.size() >= std::numeric_limits<int>::max() ||
                    !values.allFinite())
                    throw std::invalid_argument("Invalid sparse dimensions or entries");
                std::vector<Eigen::Triplet<Scalar>> entries;
                entries.reserve(values.size());
                for (Eigen::Index k = 0; k < values.size(); ++k) {
                    if (rows[k] < 0 || rows[k] >= size || cols[k] < 0 || cols[k] >= size)
                        throw std::invalid_argument("Sparse index out of bounds");
                    entries.emplace_back(rows[k], cols[k], values[k]);
                }
                Storage result(size, size);
                result.setFromTriplets(entries.begin(), entries.end());
                return Operator(std::move(result));
            },
            Release())
        .def_static(
            "blocks",
            [](const std::vector<std::vector<const Operator *>> &blocks) {
                if (blocks.empty() || blocks.front().empty() || !blocks.front().front())
                    throw std::invalid_argument("Expected a nonempty grid of blocks");
                const auto size = blocks.front().front()->value.rows();
                constexpr auto limit = std::numeric_limits<int>::max();
                if (size <= 0 || blocks.size() > static_cast<size_t>((limit - 1) / size))
                    throw std::invalid_argument("Invalid block dimensions");
                Eigen::Index count = 0;
                for (const auto &row : blocks) {
                    if (row.size() != blocks.size())
                        throw std::invalid_argument("Expected a square grid");
                    for (const auto *block : row) {
                        if (!block || block->value.rows() != size || block->value.nonZeros() >= limit - count)
                            throw std::invalid_argument("Invalid block size");
                        count += block->value.nonZeros();
                    }
                }
                // Append in column order to avoid a second copy of the full triplet list.
                const int n = static_cast<int>(blocks.size());
                Storage result(n * size, n * size);
                result.reserve(count);
                for (int j = 0; j < n; ++j)
                    for (int col = 0; col < size; ++col) {
                        result.startVec(j * size + col);
                        for (int i = 0; i < n; ++i)
                            for (typename Storage::InnerIterator it(blocks[i][j]->value, col); it; ++it)
                                if (it.value() != Scalar{})
                                    result.insertBack(i * size + it.row(), j * size + col) = it.value();
                    }
                result.finalize();
                return Operator(std::move(result));
            },
            Release());
    cls.def("diagonal", [](const Operator &op) { return Column(op.value.diagonal()); }, Release());
    cls.def_property_readonly("size", [](const Operator &op) { return op.value.rows(); })
        .def_property_readonly("nnz", [](const Operator &op) { return op.value.nonZeros(); })
        .def(
            "dense", [](const Operator &op) { return Dense(op.value); }, Release())
        .def("get",
             [](const Operator &op, int i, int j) {
                 if (i < 0 || j < 0 || i >= op.value.rows() || j >= op.value.cols())
                     throw py::index_error();
                 return op.value.coeff(i, j);
             })
        .def("csr",
             [](const Operator &op) {
                 Eigen::SparseMatrix<Scalar, Eigen::RowMajor> csr = op.value;
                 return py::make_tuple(copy_array(csr.valuePtr(), {csr.nonZeros()}),
                                       copy_array(csr.innerIndexPtr(), {csr.nonZeros()}),
                                       copy_array(csr.outerIndexPtr(), {csr.rows() + 1}));
             })
        .def(
            "sum", [](const Operator &op) { return op.value.sum(); }, Release())
        .def(
            "sums",
            [](const Operator &op, int axis) -> Column {
                Column ones = Column::Ones(op.value.rows());
                if (axis == 0)
                    return op.value.transpose() * ones;
                return op.value * ones;
            },
            Release())
        .def(
            "apply",
            [](const Operator &op, const Dense &data, bool left) -> Dense {
                if (left && data.cols() == op.value.rows())
                    return data * op.value;
                if (!left && data.rows() == op.value.cols())
                    return op.value * data;
                throw std::invalid_argument("Matrix product dimensions do not match");
            },
            Release())
        .def(
            "scale", [](const Operator &op, Scalar scale) { return Operator(op.value * scale); }, Release())
        .def(
            "combine",
            [](const Operator &a, const Operator &b, double sign) {
                if (a.value.rows() != b.value.rows())
                    throw std::invalid_argument("Matrix shapes differ");
                return Operator(a.value + Scalar(sign) * b.value);
            },
            Release());

    cls.def(
        "solve", [](const Operator &op, const Dense &rhs) { return solve_sparse(op.value, rhs); }, Release());
    if constexpr (std::is_same_v<Scalar, double>)
        cls.def(
            "as_complex",
            [](const Operator &op) { return SparseOperator<Complex>(op.value.template cast<Complex>()); },
            Release());
}

PYBIND11_MODULE(_native, module) {
    module.def("lattice_map", [](py::array_t<double, py::array::c_style> points,
                                 py::array_t<unsigned, py::array::c_style> cells,
                                 std::array<double, 3> size, std::array<unsigned, 3> shape) {
        if (points.ndim() != 2 || points.shape(1) != 3 || points.shape(0) > 0x55555555 ||
            cells.ndim() != 2 || cells.shape(1) != 4 || cells.shape(0) > 0x3fffffff ||
            reinterpret_cast<std::uintptr_t>(points.data()) % alignof(double) ||
            reinterpret_cast<std::uintptr_t>(cells.data()) % alignof(unsigned))
            throw py::value_error("Expected aligned (N,3) points and (M,4) tetrahedra");
        auto [nx, ny, nz] = shape;
        if (nx < 2 || ny < 2 || nz < 2 || nx > 0x3fffffffU / ny / nz)
            throw py::value_error("Invalid grid dimensions");
        py::array_t<unsigned> owner({int(nz), int(ny), int(nx)});
        py::array_t<float> weights({int(nz), int(ny), int(nx), 4});
        auto p = points.data();
        auto c = cells.data();
        auto np = unsigned(points.shape(0)), nc = unsigned(cells.shape(0));
        auto o = owner.mutable_data();
        auto w = weights.mutable_data();
        int status;
        {
            py::gil_scoped_release release;
            status = lattice_map(p, np, c, nc, size.data(), nx, ny, nz, o, w);
        }
        if (status) throw py::value_error("Invalid domain, coordinates or cell indices");
        return py::make_tuple(owner, weights);
    }, py::arg("points").noconvert(), py::arg("cells").noconvert(), py::arg("size"), py::arg("shape"),
       "Map a centered xyz grid to tetrahedra. Borrow aligned C-contiguous float64 points and "
       "uint32 cells without mutation during the call. Return owned zyx uint32 IDs (UINT_MAX "
       "outside) and zyx4 float32 barycentric weights.");
    py::register_exception<ConvergenceError>(module, "ConvergenceError", PyExc_RuntimeError);
    bind_planar(module);
    module.def("tetra_edges", &tetra_edges, Release(),
               "Return unique sorted edges and six edge IDs per tetrahedron.");
    py::class_<EdgePattern>(module, "EdgePattern",
                            "Owned CSR structure for repeated tetrahedral edge systems.")
        .def(py::init<const Cells &, int, int, bool>(), py::arg("numbering"), py::arg("unknowns"),
             py::arg("workers"), py::arg("assembled"), Release());
    module.def(
        "solve_edges", &solve_edges, py::arg("local"), py::arg("cells"), py::arg("dofs"), py::arg("rhs"),
        py::arg("method"), py::arg("tolerance"), py::arg("limit"), py::arg("restart"), py::arg("workers"),
        py::arg("fallback"), py::arg("pattern") = nullptr, Release(),
        "Assemble tetrahedral complex128 blocks and return coefficients, residuals, steps and method.");
    module.def("maxwell_elements", &maxwell_elements, Release(),
               "Integrate 3D Maxwell elements on owned float64 and complex128 arrays.");
    module.def("elements", &elements<false>, py::arg("points").noconvert(), py::arg("cells").noconvert());
    module.def("quadratic_elements", &elements<true>, py::arg("points").noconvert(),
               py::arg("cells").noconvert());

    bind_operator<double>(module, "Operator");
    bind_operator<Complex>(module, "ComplexOperator");
    py::class_<MaxwellPlan>(module, "MaxwellPlan")
        .def(py::init<const Space &, int, bool, bool, const std::vector<std::array<int, 2>> &>(),
             py::arg("space"), py::arg("order"), py::arg("magnetic_x") = false, py::arg("magnetic_y") = false,
             py::arg("seam") = std::vector<std::array<int, 2>>{}, Release())
        .def_property_readonly("rotation_pairs", &MaxwellPlan::rotation_pairs)
        .def_property_readonly("transverse_indices", &MaxwellPlan::transverse_indices)
        .def(
            "tensor",
            [](const MaxwellPlan &plan, double k, const ComplexMatrix &eps, const ComplexMatrix &mu,
               int workers) {
                auto matrices = plan.tensor(k, eps, mu, workers);
                return std::make_pair(SparseOperator<Complex>(std::move(matrices.first)),
                                      SparseOperator<Complex>(std::move(matrices.second)));
            },
            Release())
        .def_property_readonly("size", &MaxwellPlan::size)
        .def_property_readonly("weights", &MaxwellPlan::weights)
        .def_property_readonly("cell_weights", &MaxwellPlan::cell_weights)
        .def_property_readonly("interpolation", &MaxwellPlan::interpolation)
        .def("fields", &MaxwellPlan::fields, Release())
        .def(
            "assemble",
            [](const MaxwellPlan &plan, double k, const ComplexMatrix &eps, const ComplexMatrix &mu,
               int workers) {
                auto matrices = plan.assemble(k, eps, mu, workers);
                return std::make_pair(SparseOperator<Complex>(std::move(matrices.first)),
                                      SparseOperator<Complex>(std::move(matrices.second)));
            },
            py::arg("k"), py::arg("eps"), py::arg("mu"), py::arg("workers") = 1, Release());

    py::class_<Space>(module, "Space")
        .def(py::init<Points, Cells, int>(), py::arg("points"), py::arg("cells"), py::arg("workers") = 1,
             Release())
        .def(py::init<Points, Cells, Eigen::VectorXi, std::vector<std::string>>(), Release())
        .def_static("box", &Space::box, Release())
        .def_static("fiber", &Space::fiber, Release())
        .def("curved", &Space::curved, Release())
        .def("quadratic", &Space::quadratic, Release())
        .def_property_readonly("order", &Space::order)
        .def_property_readonly("cell_labels", &Space::cell_labels,
                               py::return_value_policy::reference_internal)
        .def_property_readonly("region_names", &Space::region_names)
        .def_property_readonly("element_bytes", &Space::element_bytes)
        .def("elastic_product", &Space::elastic_product, Release())
        .def("element_diagonal", &Space::diagonal, Release())
        .def("apply", &Space::apply, Release())
        .def("quality", &Space::quality, Release())
        .def("refine", &Space::refine, Release())
        .def("refinement_prefix", &Space::refinement_prefix, py::arg("ranked"), py::arg("limit"),
             py::arg("nodes") = std::numeric_limits<int>::max(), Release())
        .def("optimized", &Space::optimized, Release())
        .def("indicators", &Space::indicators, Release())
        .def_property_readonly("parents", &Space::parents, py::return_value_policy::reference_internal)
        .def_property_readonly("face_parents", &Space::face_parents,
                               py::return_value_policy::reference_internal)
        .def("face_indices", &Space::face_indices, Release())
        .def_property_readonly("points", &Space::points, py::return_value_policy::reference_internal)
        .def_property_readonly("cells", &Space::cells, py::return_value_policy::reference_internal)
        .def_property_readonly("measures", &Space::measures, py::return_value_policy::reference_internal)
        .def_property_readonly("boundary_facets", &Space::facets, py::return_value_policy::reference_internal)
        .def_property_readonly("boundary_measures", &Space::boundary_measures,
                               py::return_value_policy::reference_internal)
        .def(
            "stiffness",
            [](const Space &s, const Vector &v, int workers) {
                return SparseOperator<double>(s.stiffness(v, workers));
            },
            py::arg("coefficient"), py::arg("workers") = 1, Release())
        .def(
            "complex_stiffness",
            [](const Space &s, const ComplexVector &v, int workers) {
                return SparseOperator<Complex>(s.complex_stiffness(v, workers));
            },
            py::arg("coefficient"), py::arg("workers") = 1, Release())
        .def(
            "mass",
            [](const Space &s, const Vector &v, int workers) {
                return SparseOperator<double>(s.mass(v, workers));
            },
            py::arg("coefficient"), py::arg("workers") = 1, Release())
        .def(
            "complex_mass",
            [](const Space &s, const ComplexVector &v, int workers) {
                return SparseOperator<Complex>(s.complex_mass(v, workers));
            },
            py::arg("coefficient"), py::arg("workers") = 1, Release())
        .def(
            "boundary_mass",
            [](const Space &s, const Vector &v, int workers) {
                return SparseOperator<double>(s.boundary_mass(v, workers));
            },
            py::arg("coefficient"), py::arg("workers") = 1, Release())
        .def(
            "complex_boundary_mass",
            [](const Space &s, const ComplexVector &v, int workers) {
                return SparseOperator<Complex>(s.complex_boundary_mass(v, workers));
            },
            py::arg("coefficient"), py::arg("workers") = 1, Release())
        .def("steady", [](const Space &space, const Vector &coefficient, const Vector &source,
                          const Vector &inward, const Vector &robin, const Eigen::VectorXi &fixed,
                          const Vector &prescribed, int workers, const py::object &callback, bool skip_assembly) {
            std::function<Vector(Sparse, Vector)> solve;
            if (!callback.is_none())
                solve = [&](Sparse matrix, Vector rhs) {
                    py::gil_scoped_acquire acquire;
                    return callback(SparseOperator<double>(std::move(matrix)), std::move(rhs)).cast<Vector>();
                };
            py::gil_scoped_release release;
            return space.steady(coefficient, source, inward, robin, fixed, prescribed, workers, solve, skip_assembly);
        }, py::arg("coefficient"), py::arg("source"), py::arg("inward"), py::arg("robin"),
           py::arg("fixed"), py::arg("prescribed"), py::arg("workers"), py::arg("callback") = py::none(), py::arg("skip_assembly") = false)
        .def("sample_grid", &Space::sample_grid, py::arg("values"), py::arg("x"), py::arg("y"),
             py::arg("workers") = 1, Release())
        .def("modes", &Space::modes, py::arg("wavelength"), py::arg("index"), py::arg("count"),
             py::arg("workers") = 1, Release());

    py::class_<AssemblyPlan>(module, "AssemblyPlan")
        .def(py::init<const Space &, int>(), py::keep_alive<1, 2>(), Release())
        .def_property_readonly("storage_bytes", &AssemblyPlan::bytes)
        .def(
            "assemble",
            [](const AssemblyPlan &plan, const Vector &diffusion, const Vector &reaction,
               const Vector &boundary, int workers) {
                return SparseOperator<double>(plan.assemble(diffusion, reaction, boundary, workers));
            },
            Release());

    py::class_<Sample>(module, "Sample")
        .def(py::init<Sample::Position, Sample::Position>())
        .def("add_layer", &Sample::add_layer)
        .def("boundary_layers", &Sample::boundary_layers)
        .def("feature_sizing", &Sample::feature_sizing)
        .def("add_box", &Sample::add_box)
        .def("add_sphere", &Sample::add_sphere)
        .def("add_solid", &Sample::add_solid)
        .def("add_implicit", &Sample::add_implicit)
        .def("add_surface", &Sample::add_surface)
        .def("combine", &Sample::combine)
        .def("refine_point", &Sample::refine_point)
        .def("refine_interface", &Sample::refine_interface)
        .def("refine_region", &Sample::refine_region)
        .def("set_spacing", &Sample::set_spacing)
        .def_property_readonly_static("preserves_mesh_planes", [](py::object) { return true; })
        .def("add_footprint", &Sample::add_footprint)
        .def("mesh_memberships", [](const Sample &source, Sample::Position resolution, int budget,
                                     const std::vector<double> &planes, int workers, int passes) {
            if (passes < 0 || passes > 5)
                throw std::invalid_argument("Choose zero to five optimization passes");
            Sample snapshot(source);
            std::vector<int> masks;
            py::gil_scoped_release release;
            auto space = snapshot.mesh(resolution, workers, passes, budget, &masks, planes);
            if (budget > 0 && masks.size() > static_cast<size_t>(budget))
                throw std::overflow_error("Optimized mesh exceeds tetrahedron budget");
            return std::make_pair(std::move(space), std::move(masks));
        }, py::arg("resolution"), py::arg("budget"), py::arg("planes"),
           py::arg("workers") = 1, py::arg("passes") = 0)
        .def("mesh", [](const Sample &source, Sample::Position resolution, int workers, int optimize,
                        int budget) {
            // Snapshot while holding the GIL so edits cannot race a long mesh build.
            Sample snapshot(source);
            py::gil_scoped_release release;
            return snapshot.mesh(resolution, workers, optimize, budget);
        }, py::arg("resolution"), py::arg("workers"), py::arg("optimize"), py::arg("budget") = 0);

    py::class_<SymmetricSolver>(module, "SymmetricSolver")
        .def(py::init([](const SparseOperator<double> &op, const std::string &method,
                         const std::string &preconditioner, double tolerance, int limit, int workers) {
                 return std::make_unique<SymmetricSolver>(op.value, method, preconditioner, tolerance, limit, workers);
             }),
             Release())
        .def("solve", &SymmetricSolver::solve, Release())
        .def("refactor",
             [](SymmetricSolver &solver, const SparseOperator<double> &op) { solver.refactor(op.value); });
    py::class_<DiffusionSolver>(module, "DiffusionSolver")
        .def(py::init<const Space &, const Vector &, const Vector &, const Vector &, const std::string &,
                      const std::string &, double, int, int>(),
             py::arg("space"), py::arg("diffusion"), py::arg("absorption"), py::arg("leakage"),
             py::arg("method") = "direct", py::arg("preconditioner") = "auto", py::arg("tolerance") = 1e-10,
             py::arg("max_iterations") = 0, py::arg("workers") = 1, Release())
        .def("matrix", [](const DiffusionSolver &solver) { return SparseOperator<double>(solver.matrix()); }, Release())
        .def("load", &DiffusionSolver::load, Release())
        .def("solve_with_info", &DiffusionSolver::solve_with_info, Release())
        .def("solve", &DiffusionSolver::solve, Release());
}
