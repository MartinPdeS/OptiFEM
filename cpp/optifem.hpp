#pragma once

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <Eigen/SparseCholesky>
#include <array>
#include <complex>
#include <Eigen/IterativeLinearSolvers>
#include <tuple>
#include <functional>
#include <string>
#include <cstdint>
#include <utility>
#include <vector>

namespace optifem {
using Points = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Cells = Eigen::Matrix<std::int64_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;
using Sparse = Eigen::SparseMatrix<double>;
using Complex = std::complex<double>;
using ComplexVector = Eigen::VectorXcd;
using ComplexMatrix = Eigen::MatrixXcd;
using ComplexSparse = Eigen::SparseMatrix<Complex>;

// The callable owns the LU storage independently of the assembled matrix.
template <class Dense> struct SparseFactors {
    std::function<Dense(const Dense &)> solve;
};
SparseFactors<Matrix> factorize(const Sparse &matrix);
SparseFactors<ComplexMatrix> factorize(const ComplexSparse &matrix);

Matrix solve_sparse(const Sparse &matrix, const Matrix &rhs);
ComplexMatrix solve_sparse(const ComplexSparse &matrix, const ComplexMatrix &rhs);

// Midpoint order for affine tetrahedra. The first three edges also
// define the quadratic triangle ordering on each oriented face.
inline constexpr int simplex_edges[6][2] = {{0, 1}, {1, 2}, {2, 0}, {0, 3}, {1, 3}, {2, 3}};

// Inputs are copied or moved into owned storage. Element blocks are flattened
// in row-major order. Global matrix and solve results are independent values.
class Space {
  public:
    Space(Points coordinates, Cells connectivity);
    Space(Points coordinates, Cells connectivity, Eigen::VectorXi labels, std::vector<std::string> names);
    static Space box(const std::array<double, 3> &size, const std::array<int, 3> &shape);
    static Space fiber(double core, double outer, int resolution, int order = 1);
    Space quadratic(const std::vector<double> &radii = {}) const;

    const Points &points() const { return points_; }
    const Cells &cells() const { return cells_; }
    const Cells &facets() const { return facets_; }
    const Vector &measures() const { return measures_; }
    const Vector &boundary_measures() const { return boundary_measures_; }
    const Points &local_stiffness() const { return stiffness_; }
    const Points &local_mass() const { return mass_; }
    const Eigen::VectorXi &cell_labels() const { return labels_; }
    const std::vector<std::string> &region_names() const { return names_; }
    Eigen::VectorXi face_indices(const std::string &name) const;
    Vector quality() const;
    Space refine(const Eigen::VectorXi &marked) const;
    Space optimized(int passes) const;
    const Eigen::VectorXi &parents() const { return parents_; }
    const Eigen::VectorXi &face_parents() const { return face_parents_; }
    std::pair<Vector, double> indicators(const Vector &field, const Vector &diffusion, const Vector &reaction,
                                         const Vector &source, const Vector &leakage,
                                         const Vector &boundary) const;
    int order() const { return cells_.cols() == points_.cols() + 1 ? 1 : 2; }

    Matrix sample_grid(const Vector &values, const Vector &x, const Vector &y) const;
    Sparse stiffness(const Vector &coefficient, int workers = 1) const;
    ComplexSparse complex_stiffness(const ComplexVector &coefficient, int workers = 1) const;
    Sparse mass(const Vector &coefficient, int workers = 1) const;
    ComplexSparse complex_mass(const ComplexVector &coefficient, int workers = 1) const;
    Sparse boundary_mass(const Vector &coefficient, int workers = 1) const;
    ComplexSparse complex_boundary_mass(const ComplexVector &coefficient, int workers = 1) const;
    std::pair<Vector, Matrix> modes(double wavelength, const Vector &index, int count = 1,
                                    int workers = 1) const;

  private:
    friend class Sample;
    static std::pair<Points, Cells> lattice(const std::array<int, 3> &shape);
    Eigen::VectorXi labels_, parents_, face_parents_;
    std::vector<std::string> names_ = {"background"};
    Points points_;
    Cells cells_, facets_;
    Vector measures_, boundary_measures_;
    Points stiffness_, mass_, boundary_mass_;
    void affine_elements();
    void quadratic_elements();
    void build_boundary();
};

// All geometry and spacing use meters. Each mesh is an independent snapshot.
class Sample {
  public:
    using Position = std::array<double, 3>;
    Sample(Position size, Position origin = {});
    void add_layer(const std::string &name, double thickness);
    void add_box(const std::string &name, Position origin, Position size);
    void add_sphere(const std::string &name, Position center, double radius);
    using Distance = std::function<double(const Eigen::Vector3d &)>;
    void add_solid(const std::string &name, const std::string &kind, Position center, Position radii,
                   Eigen::Matrix3d rotation);
    void add_implicit(const std::string &name, Position lower, Position upper, Distance distance);
    void add_surface(const std::string &name, const Points &triangles);
    void combine(const std::string &name, const std::string &first, const std::string &second,
                 const std::string &operation);
    void refine_region(const std::string &name, double resolution, double transition = 0);
    void refine_interface(const std::string &name, double resolution, double distance, double transition = 0);
    void refine_point(Position position, double resolution, double radius, double transition = 0);
    Space mesh(double resolution, int workers = 1, int optimize = 0) const;

  private:
    struct Region {
        std::string name;
        Position lower, upper;
        double radius = 0;
        Distance distance{};
        bool callback = false;
        bool layer = false;
        bool fitted = false;
    };
    struct Field {
        Distance distance;
        double spacing, transition;
        std::string region;
        bool interface;
    };
    std::vector<Field> fields_;
    const Region &find(const std::string &name) const;
    void insert(Region region);
    Position lower_, upper_;
    double depth_;
    std::vector<Region> regions_;
};

// The factors, preconditioner and load maps belong to the solver. No mesh lifetime
// dependency remains once construction succeeds.
class DiffusionSolver {
  public:
    DiffusionSolver(const Space &space, const Vector &diffusion, const Vector &absorption,
                    const Vector &leakage, const std::string &method = "direct",
                    const std::string &preconditioner = "auto", double tolerance = 1e-10,
                    int max_iterations = 0, int workers = 1);
    using Report = std::tuple<Matrix, Eigen::VectorXi, Vector>;
    Report solve_with_info(const Matrix &boundary_source = {}, const Matrix &volume_source = {}) const;
    Matrix solve(const Matrix &boundary_source = {}, const Matrix &volume_source = {}) const;

  private:
    Eigen::SimplicialLDLT<Sparse> factor_;
    Sparse boundary_load_, volume_load_, system_;
    Eigen::IncompleteCholesky<double> incomplete_;
    Vector inverse_diagonal_;
    std::string preconditioner_;
    double tolerance_;
    int max_iterations_;
};
} // namespace optifem
