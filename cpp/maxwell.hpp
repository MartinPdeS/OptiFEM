#pragma once
#include "optifem.hpp"

namespace optifem {
using Points3C = Eigen::Matrix<Complex, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
// Return sorted vertex pairs and per-cell indices into the pair table.
std::pair<Cells, Cells> tetra_edges(const Cells &cells);

// Own the numbering and row layout across concurrent wavelength solves.
struct EdgePattern {
    Cells numbering;
    std::vector<int> offsets, occurrences, outer, inner, slots;
    EdgePattern(const Cells &dofs, int n, int workers, bool assembled = true, bool reuse = true);
};

// Own the returned coefficients and true residuals at successive restarts.
std::tuple<ComplexVector, std::vector<double>, int, std::string>
solve_edges(const Points3C &local, const Cells &cells, const Cells &dofs, const ComplexVector &rhs,
            std::string method, double tolerance, int limit, int restart, int workers, bool fallback,
            const EdgePattern *prepared = nullptr);

// Inputs are owned by this call. Rows store one tetrahedron each.
std::pair<Points3C, Points3C> maxwell_elements(Points gradients, Points3C curl_weight, Points3C mass_weight,
                                               Points3C source, ComplexVector polarization, Points nodes,
                                               Vector weights, int order, int workers);

// Own all topology and geometry. Calls read this plan and return independent storage.
class MaxwellPlan {
    struct Triangle {
        std::array<int, 25> dof{};
        std::array<int, 3> sign{};
        std::array<Eigen::Vector2d, 3> gradient;
        std::array<Eigen::Vector2d, 3> edge_offset;
        double area;
    };
    struct Basis {
        std::array<Eigen::Vector2d, 25> mixed;
        std::array<double, 15> curl{};
        std::array<double, 10> scalar{};
    };
    // A plan owns immutable CSC topology and packed local contribution indices.
    // Concurrent solves allocate their own element values and result matrices.
    struct Pattern {
        std::vector<int> outer, rows, offsets, terms;
        ComplexSparse reduce(const ComplexMatrix &local, int workers) const;
    };
    Pattern pattern(int dimension) const;
    Pattern left_pattern, right_pattern;
    std::vector<Triangle> triangles;
    std::vector<Eigen::Vector3d> points;
    Vector weights_;
    Matrix cell_weights_;
    bool curved;
    std::vector<int> companion;
    std::vector<std::array<int, 3>> seam_pairs;
    int transverse, width, size_ = 0;
    Eigen::Matrix2d deformation(const Triangle &cell, const Eigen::Vector3d &p) const;
    Basis evaluate(const Triangle &cell, const Eigen::Vector3d &point, double k) const;
    void validate(double k, const ComplexMatrix &mu) const;

  public:
    MaxwellPlan(const Space &space, int order, bool magnetic_x = false, bool magnetic_y = false,
                const std::vector<std::array<int, 2>> &seam = {});
    const std::vector<std::array<int, 3>> &rotation_pairs() const { return seam_pairs; }
    const std::vector<int> &transverse_indices() const { return companion; }
    std::pair<ComplexSparse, ComplexSparse> tensor(double k, const ComplexMatrix &eps,
                                                   const ComplexMatrix &mu, int workers) const;
    int size() const { return size_; }
    Matrix cell_weights() const { return cell_weights_; }
    Matrix interpolation() const;
    Vector weights() const { return weights_; }
    std::pair<ComplexSparse, ComplexSparse> assemble(double k, const ComplexMatrix &eps,
                                                     const ComplexMatrix &mu, int workers = 1) const;
    std::pair<ComplexMatrix, ComplexMatrix>
    fields(double k, const ComplexMatrix &mu, const ComplexVector &indices, const ComplexMatrix &field) const;
};
} // namespace optifem
