#include "adapt.hpp"
#include <algorithm>
#include <cmath>
#include <memory>

namespace optifem {
using namespace detail;
static Point point(const Sample::Position &p) {
    return Eigen::Map<const Point>(p.data());
}
static Sample::Position coords(const Point &p) {
    return {p.x(), p.y(), p.z()};
}

// Fit vertical sides through the lattice. The caller clips memberships at the
// exact z planes after splitting all intersecting edges.
void Sample::add_footprint(const std::string &name, Position lower, Position upper,
                           const std::vector<std::array<double, 2>> &polygon) {
    const double cx = (lower[0] + upper[0]) / 2, cy = (lower[1] + upper[1]) / 2;
    const double radius = (upper[0] - lower[0]) / 2;
    add_implicit(name, lower, upper, [=](const Eigen::Vector3d &point) {
        const double x = point.x(), y = point.y();
        if (polygon.empty())
            return std::hypot(x - cx, y - cy) - radius;
        bool inside = false;
        double distance = std::numeric_limits<double>::infinity();
        auto a = polygon.back();
        for (auto b : polygon) {
            const double dx = b[0] - a[0], dy = b[1] - a[1], u = x - a[0], v = y - a[1];
            if ((b[1] > y) != (a[1] > y) && u < v * dx / dy)
                inside = !inside;
            const double length2 = dx * dx + dy * dy;
            if (length2 > 0) {
                const double t = std::clamp((u * dx + v * dy) / length2, 0., 1.);
                distance = std::min(distance, std::hypot(u - t * dx, v - t * dy));
            }
            a = b;
        }
        return inside ? -distance : distance;
    });
    regions_.back().circular_footprint = polygon.empty();
}

void Sample::add_solid(const std::string &name, const std::string &kind, Position center, Position radii,
                       Eigen::Matrix3d rotation) {
    Point c = point(center), r = point(radii);
    if (!r.allFinite() || r.minCoeff() <= 0 || !rotation.isUnitary(1e-10) ||
        std::abs(rotation.determinant() - 1) > 1e-10)
        throw std::invalid_argument("Invalid radii or rotation");
    Point extent;
    if (kind == "ellipsoid")
        extent = (rotation * r.asDiagonal()).rowwise().norm();
    else if (kind == "box")
        extent = rotation.cwiseAbs() * r;
    else if (kind == "cylinder") {
        for (int i = 0; i < 3; ++i)
            extent[i] = r.x() * rotation.row(i).head<2>().norm() + r.z() * std::abs(rotation(i, 2));
    } else
        throw std::invalid_argument("Unknown solid");
    Region region{name, coords(c - extent), coords(c + extent)};
    region.distance = [=](const Point &x) {
        Point q = (rotation.transpose() * (x - c)).cwiseAbs();
        if (kind == "ellipsoid") {
            // First-order distance estimate near the zero level set.
            Point u = q.cwiseQuotient(r);
            double norm = u.norm();
            return norm == 0 ? -r.minCoeff() : (norm - 1) * norm / u.cwiseQuotient(r).norm();
        }
        if (kind == "cylinder") {
            Eigen::Vector2d d(q.head<2>().norm() - r.x(), q.z() - r.z());
            return d.cwiseMax(0.).norm() + std::min(d.maxCoeff(), 0.);
        }
        Point d = q - r;
        return d.cwiseMax(0.).norm() + std::min(d.maxCoeff(), 0.);
    };
    insert(std::move(region));
}
void Sample::add_implicit(const std::string &name, Position lower, Position upper, Distance distance) {
    if (!distance)
        throw std::invalid_argument("Missing distance function");
    Region region{name, lower, upper};
    region.callback = true;
    region.distance = [distance](const Point &p) {
        double value = distance(p);
        if (!std::isfinite(value))
            throw std::invalid_argument("Nonfinite implicit distance");
        return value;
    };
    insert(std::move(region));
}
const Sample::Region &Sample::find(const std::string &name) const {
    for (auto &region : regions_)
        if (region.name == name)
            return region;
    throw std::invalid_argument("Unknown region: " + name);
}

void Sample::combine(const std::string &name, const std::string &first, const std::string &second,
                     const std::string &operation) {
    auto a = find(first), b = find(second);
    if (first == second || a.layer || b.layer ||
        (operation != "union" && operation != "intersection" && operation != "difference"))
        throw std::invalid_argument("Expected two distinct inclusions and union, intersection or difference");
    for (auto &field : fields_)
        if (field.region == first || field.region == second)
            throw std::invalid_argument("Combine shapes before refining them");
    Region result{name, a.lower, a.upper};
    for (int i = 0; i < 3; ++i) {
        if (operation == "union") {
            result.lower[i] = std::min(a.lower[i], b.lower[i]);
            result.upper[i] = std::max(a.upper[i], b.upper[i]);
        } else if (operation == "intersection") {
            result.lower[i] = std::max(a.lower[i], b.lower[i]);
            result.upper[i] = std::min(a.upper[i], b.upper[i]);
        }
    }
    result.callback = a.callback || b.callback;
    result.distance = [a, b, operation](const Point &p) {
        double x = a.distance(p), y = b.distance(p);
        return operation == "union" ? std::min(x, y) : std::max(x, operation == "difference" ? -y : y);
    };
    Sample next = *this;
    next.regions_.erase(std::remove_if(next.regions_.begin(), next.regions_.end(),
                                       [&](const Region &r) { return r.name == first || r.name == second; }),
                        next.regions_.end());
    next.insert(std::move(result));
    regions_.swap(next.regions_);
}

// Winding number gives the sign for a consistently oriented closed surface.
// Distances use the closest point on the triangle or one of its edges.
void Sample::add_surface(const std::string &name, const Points &triangles) {
    if (triangles.cols() != 3 || triangles.rows() < 12 || triangles.rows() % 3 || !triangles.allFinite())
        throw std::invalid_argument("Expected finite triangle triples");
    using Segment = std::pair<Position, Position>;
    std::map<Segment, std::pair<int, int>> incidence;
    auto mesh = std::make_shared<std::vector<std::array<Point, 3>>>();
    for (Eigen::Index i = 0; i < triangles.rows(); i += 3) {
        std::array<Point, 3> t = {triangles.row(i).transpose(), triangles.row(i + 1).transpose(),
                                  triangles.row(i + 2).transpose()};
        if ((t[1] - t[0]).cross(t[2] - t[0]).squaredNorm() == 0)
            throw std::invalid_argument("Degenerate surface triangle");
        for (int j = 0; j < 3; ++j) {
            Position a = coords(t[j]), b = coords(t[(j + 1) % 3]);
            auto &entry = incidence[std::minmax(a, b)];
            ++entry.first;
            entry.second += a < b ? 1 : -1;
        }
        mesh->push_back(t);
    }
    for (auto &entry : incidence)
        if (entry.second != std::make_pair(2, 0))
            throw std::invalid_argument("Surface must be closed and consistently oriented");
    Region region{name, coords(triangles.colwise().minCoeff().transpose()),
                  coords(triangles.colwise().maxCoeff().transpose())};
    region.distance = [mesh](const Point &p) {
        double angle = 0, dist2 = std::numeric_limits<double>::infinity();
        for (const auto &t : *mesh) {
            Point a = t[0] - p, b = t[1] - p, c = t[2] - p;
            Point n = (b - a).cross(c - a);
            bool inside = true;
            for (int j = 0; j < 3; ++j) {
                Point d = t[(j + 1) % 3] - t[j], v = p - t[j];
                if (d.cross(v).dot(n) < 0)
                    inside = false;
                dist2 =
                    std::min(dist2, (v - d * std::clamp(v.dot(d) / d.squaredNorm(), 0., 1.)).squaredNorm());
            }
            if (inside)
                dist2 = std::min(dist2, a.dot(n) * a.dot(n) / n.squaredNorm());
            angle += 2 * std::atan2(a.dot(b.cross(c)), a.norm() * b.norm() * c.norm() + a.dot(b) * c.norm() +
                                                           b.dot(c) * a.norm() + c.dot(a) * b.norm());
        }
        return (std::abs(angle) > 6 ? -1. : 1.) * std::sqrt(dist2);
    };
    insert(std::move(region));
}
} // namespace optifem
