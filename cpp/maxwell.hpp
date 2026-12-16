#pragma once
#include "optifem.hpp"

namespace optifem {
// Own all topology and geometry. Calls read this plan and return independent storage.
class MaxwellPlan {
    struct Triangle {
        std::array<int, 14> dof{};
        std::array<int, 3> sign{};
        std::array<Eigen::Vector2d, 3> gradient;
        double area;
    };
    struct Basis {
        std::array<Eigen::Vector2d, 14> mixed;
        std::array<double, 8> curl{};
        std::array<double, 6> scalar{};
    };
    std::vector<Triangle> triangles;
    std::vector<Eigen::Vector3d> points;
    Vector weights_;
    int transverse, width, size_ = 0;
    Basis evaluate(const Triangle &cell, const Eigen::Vector3d &point, double k) const;
    void validate(double k, const ComplexMatrix &mu) const;

  public:
    MaxwellPlan(const Space &space, int order);
    int size() const { return size_; }
    Vector weights() const { return weights_; }
    std::pair<ComplexSparse, ComplexSparse> assemble(double k, const ComplexMatrix &eps,
                                                     const ComplexMatrix &mu) const;
    std::pair<ComplexMatrix, ComplexMatrix>
    fields(double k, const ComplexMatrix &mu, const ComplexVector &indices, const ComplexMatrix &field) const;
};
} // namespace optifem
