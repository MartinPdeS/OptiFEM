#include "adapt.hpp"
#include <algorithm>
#include <cmath>

namespace optifem {
using namespace detail;

// Squared residual indicators for piecewise constant coefficients on P1
// simplices. The two-dimensional problem uses homogeneous Dirichlet data.
std::pair<Vector, double> Space::indicators(const Vector &field, const Vector &diffusion,
                                            const Vector &reaction, const Vector &source,
                                            const Vector &leakage, const Vector &boundary) const {
    const int dim = points_.cols(), count = cells_.rows(), nf = facets_.rows();
    if (order() != 1 || field.size() != points_.rows() || diffusion.size() != count ||
        reaction.size() != count || source.size() != count || leakage.size() != nf || boundary.size() != nf ||
        diffusion.minCoeff() <= 0 || !field.allFinite() || !diffusion.allFinite() || !reaction.allFinite() ||
        !source.allFinite() || !leakage.allFinite() || !boundary.allFinite())
        throw std::invalid_argument("Invalid residual inputs");
    Grid grid(points_, cells_);
    struct Side {
        int cell;
        double flux;
    };
    std::map<Face, Side> pending;
    std::map<Face, int> exterior;
    if (dim == 3)
        for (int f = 0; f < nf; ++f)
            exterior[{int(facets_(f, 0)), int(facets_(f, 1)), int(facets_(f, 2))}] = f;
    double energy = 0;
    Vector eta = Vector::Zero(count);
    // Exact mean of the square of a linear function over a simplex.
    auto mean_square = [&](const auto &vertices, int n, double offset, double slope) {
        double sum = 0, squares = 0;
        for (int i = 0; i < n; ++i) {
            double value = offset + slope * field[vertices[i]];
            sum += value;
            squares += value * value;
        }
        return (sum * sum + squares) / (n * (n + 1));
    };
    for (int t = 0; t < count; ++t) {
        auto &c = grid.cells[t];
        auto &p = grid.points;
        double h = grid.longest(c).second;
        eta[t] += h * h * measures_[t] * mean_square(c, dim + 1, source[t], -reaction[t]) / diffusion[t];
        Eigen::Matrix3d basis = Eigen::Matrix3d::Identity();
        Point delta = Point::Zero();
        for (int j = 0; j < dim; ++j) {
            basis.row(j) = (p[c[j + 1]] - p[c[0]]).transpose();
            delta[j] = field[c[j + 1]] - field[c[0]];
        }
        Point flux = diffusion[t] * basis.inverse() * delta;
        energy += measures_[t] * flux.squaredNorm() / diffusion[t];
        if (dim == 3)
            energy += measures_[t] * reaction[t] * mean_square(c, dim + 1, 0., 1.);
        for (int i = 0; i <= dim; ++i) {
            Face f = {-1, -1, -1};
            for (int j = 0; j < dim; ++j)
                f[j] = c[(i + j + 1) % (dim + 1)];
            std::sort(f.begin(), f.begin() + dim);
            Point edge = p[f[1]] - p[f[0]];
            Point normal = edge.cross(dim == 3 ? Point(p[f[2]] - p[f[0]]) : Point(0, 0, 1));
            if (normal.dot(p[c[i]] - p[f[0]]) > 0)
                normal = -normal;
            double area = normal.norm() / (dim == 3 ? 2 : 1);
            double scale = area * (dim == 3 ? std::sqrt(area) : area);
            double value = normal.normalized().dot(flux);
            auto it = exterior.find(f);
            if (it != exterior.end()) {
                int b = it->second;
                energy += area * leakage[b] * mean_square(f, dim, 0., 1.);
                eta[t] += scale * mean_square(f, dim, boundary[b] - value, -leakage[b]) / diffusion[t];
            } else {
                auto [other, fresh] = pending.emplace(f, Side{t, value});
                if (!fresh) {
                    int s = other->second.cell;
                    double jump = value + other->second.flux;
                    double contribution = scale * jump * jump / (diffusion[t] + diffusion[s]);
                    eta[t] += contribution;
                    eta[s] += contribution;
                    pending.erase(other);
                }
            }
        }
    }
    if (!eta.allFinite() || !std::isfinite(energy))
        throw std::overflow_error("Nonfinite residual estimate");
    return {std::move(eta), energy};
}
} // namespace optifem
