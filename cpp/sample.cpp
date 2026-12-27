#include "adapt.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>

namespace optifem {
using namespace detail;
namespace {
void positive(double value) {
    if (!(value > 0) || !std::isfinite(value))
        throw std::invalid_argument("Expected a finite positive length");
}

// Split all cells incident on an intersected edge at the same point. Every
// tetrahedron uses the same global edge order, so shared faces get the same
// diagonals even when the cells have different local vertex orderings.
void fit_surface(Grid &grid, const Sample::Distance &distance, double scale, int label, int workers,
                 bool accumulate) {
    auto &points = grid.points;
    auto &cells = grid.cells;
    auto &labels = grid.labels;
    std::vector<int> side(points.size());
    const double tolerance = scale * 1e-8;
    parallel(points.size(), workers, [&](int i) {
        const double value = distance(points[i]);
        side[i] = value < -tolerance ? -1 : (value > tolerance ? 1 : 0);
    });
    std::map<std::pair<int, int>, int> intersections;
    for (size_t t = 0; t < cells.size(); ++t) {
        while (true) {
            const Tet tet = cells[t];
            int inside = -1, outside = -1;
            for (int i = 0; i < 4; ++i) {
                if (side[tet[i]] < 0 && (inside < 0 || tet[i] < tet[inside]))
                    inside = i;
                if (side[tet[i]] > 0 && (outside < 0 || tet[i] < tet[outside]))
                    outside = i;
            }
            if (inside < 0 || outside < 0) {
                if (inside >= 0)
                    labels[t] = accumulate ? labels[t] | label : label;
                break;
            }
            const int a = tet[inside], b = tet[outside];
            auto [entry, fresh] =
                intersections.emplace(std::make_pair(a, b), static_cast<int>(points.size()));
            if (fresh) {
                Point lo = points[a], hi = points[b], crossing;
                for (int step = 0; step < 42; ++step) {
                    crossing = (lo + hi) / 2;
                    double d = distance(crossing);
                    if (std::abs(d) < scale * 1e-13)
                        break;
                    if (d < 0)
                        lo = crossing;
                    else
                        hi = crossing;
                }
                points.push_back(crossing);
                side.push_back(0);
            }
            if (cells.size() >= grid.max_cells)
                throw std::overflow_error("Too many tetrahedra");
            Tet other = tet;
            cells[t][outside] = entry->second;
            other[inside] = entry->second;
            cells.push_back(other);
            labels.push_back(labels[t]);
        }
    }
}
} // namespace

Sample::Sample(Position size, Position origin) : lower_(origin), depth_(origin[2]) {
    for (int axis = 0; axis < 3; ++axis) {
        positive(size[axis]);
        upper_[axis] = origin[axis] + size[axis];
        if (!std::isfinite(upper_[axis]) || upper_[axis] <= origin[axis])
            throw std::invalid_argument("Invalid sample bounds");
    }
}

void Sample::insert(Region region) {
    if (region.name.empty() || region.name == "background")
        throw std::invalid_argument("Invalid region name");
    for (const auto &other : regions_)
        if (region.name == other.name)
            throw std::invalid_argument("Duplicate region name: " + region.name);
    for (int a = 0; a < 3; ++a) {
        const double tol =
            32 * std::numeric_limits<double>::epsilon() * std::max(std::abs(lower_[a]), std::abs(upper_[a]));
        if (!(region.lower[a] >= lower_[a] - tol && region.upper[a] <= upper_[a] + tol &&
              region.upper[a] > region.lower[a]))
            throw std::invalid_argument("Region must fit inside the sample");
        region.lower[a] = std::max(lower_[a], region.lower[a]);
        region.upper[a] = std::min(upper_[a], region.upper[a]);
    }
    if (!region.distance) {
        Point lower = Eigen::Map<Point>(region.lower.data()), upper = Eigen::Map<Point>(region.upper.data());
        Point center = (lower + upper) / 2, half = (upper - lower) / 2;
        if (region.radius)
            region.distance = [center, r = region.radius](const Point &p) { return (p - center).norm() - r; };
        else
            region.distance = [center, half](const Point &p) {
                Point d = (p - center).cwiseAbs() - half;
                return d.cwiseMax(0.).norm() + std::min(d.maxCoeff(), 0.);
            };
    } else
        region.fitted = true;
    regions_.push_back(std::move(region));
}

void Sample::add_layer(const std::string &name, double thickness) {
    positive(thickness);
    Region layer{name, lower_, upper_};
    layer.layer = true;
    layer.lower[2] = depth_;
    layer.upper[2] = depth_ + thickness;
    insert(layer);
    depth_ = regions_.back().upper[2];
}

void Sample::add_box(const std::string &name, Position origin, Position size) {
    Region box{name, origin, origin};
    for (int a = 0; a < 3; ++a) {
        positive(size[a]);
        box.upper[a] += size[a];
    }
    insert(box);
}

void Sample::add_sphere(const std::string &name, Position center, double radius) {
    positive(radius);
    Region sphere{name, center, center, radius};
    for (int a = 0; a < 3; ++a) {
        sphere.lower[a] -= radius;
        sphere.upper[a] += radius;
    }
    insert(sphere);
}

void Sample::refine_region(const std::string &name, double resolution, double transition) {
    positive(resolution);
    if (transition != 0)
        positive(transition);
    auto &region = find(name);
    for (auto &field : fields_)
        if (!field.interface && field.region == name) {
            field.spacing = resolution;
            field.transition = transition;
            return;
        }
    fields_.push_back({region.distance, resolution, transition, name, false});
}
void Sample::refine_interface(const std::string &name, double resolution, double distance,
                              double transition) {
    positive(resolution);
    if (distance != 0)
        positive(distance);
    if (transition != 0)
        positive(transition);
    auto &region = find(name);
    fields_.push_back({[d = region.distance, distance](const Point &p) { return std::abs(d(p)) - distance; },
                       resolution, transition, name, true});
}
void Sample::refine_point(Position position, double resolution, double radius, double transition) {
    positive(resolution);
    if (radius != 0)
        positive(radius);
    if (transition != 0)
        positive(transition);
    for (int a = 0; a < 3; ++a)
        if (!(position[a] >= lower_[a] && position[a] <= upper_[a]))
            throw std::invalid_argument("Point outside sample");
    Point center = Eigen::Map<Point>(position.data());
    fields_.push_back({[center, radius](const Point &p) { return (p - center).norm() - radius; }, resolution,
                       transition, "", false});
}

void Sample::boundary_layers(const std::string &face, double first, int count, double growth) {
    auto axis = std::string("xyz").find(face.empty() ? '?' : face[0]);
    if (axis >= 3 || (face.substr(1) != "_min" && face.substr(1) != "_max") || count < 1 || count > 256 ||
        !std::isfinite(growth) || growth < 1)
        throw std::invalid_argument("Invalid boundary layer settings");
    positive(first);
    const bool high = face.substr(1) == "_max";
    double start = high ? upper_[axis] : lower_[axis];
    std::vector<double> cuts;
    for (int i = 0; i < count; ++i) {
        double next = start + (high ? -first : first);
        if (!(next > lower_[axis] && next < upper_[axis]) || next == start)
            throw std::invalid_argument("Boundary layers must fit inside the sample");
        cuts.push_back(next);
        start = next;
        first *= growth;
    }
    layers_[axis].insert(layers_[axis].end(), cuts.begin(), cuts.end());
}

void Sample::feature_sizing(int intervals, double chord) {
    if (intervals < 1 || intervals > 32 || !std::isfinite(chord) || chord < 0)
        throw std::invalid_argument("Invalid feature sizing");
    intervals_ = intervals;
    chord_ = chord;
}

Space Sample::mesh(double resolution, int workers, int optimize) const {
    return mesh({resolution, resolution, resolution}, workers, optimize);
}

void Sample::set_spacing(const std::string &name, Position spacing) {
    const auto &region = find(name);
    if (region.fitted || region.radius)
        throw std::invalid_argument("Axis spacing requires a layer or box");
    for (double step : spacing)
        positive(step);
    for (auto &item : spacing_)
        if (item.first == name) {
            item.second = spacing;
            return;
        }
    spacing_.emplace_back(name, spacing);
}

Space Sample::mesh(Position base, int workers, int optimize, int budget, std::vector<int> *memberships,
                   const std::vector<double> &planes) const {
    if (budget < 0 || (memberships && regions_.size() > 30))
        throw std::invalid_argument("Invalid mesh budget or region count");
    const int limit = budget ? std::min(budget, cell_limit) : cell_limit;
    int remaining = limit / 6;
    for (double step : base)
        positive(step);
    const double resolution = *std::max_element(base.begin(), base.end());
    if (workers < 1 || workers > 64 || optimize < 0)
        throw std::invalid_argument("Invalid worker count or optimization passes");
    auto fields = fields_;
    bool callbacks = false;
    for (const auto &r : regions_) {
        if (!r.radius && !r.fitted)
            continue;
        callbacks |= r.callback;
        if (chord_ > 0 && r.radius > 0) {
            const double sag = std::min(chord_, 0.5 * r.radius);
            const double edge = 2 * std::sqrt(sag * (2 * r.radius - sag));
            fields.push_back({[distance = r.distance](const Point &p) { return std::abs(distance(p)); },
                              edge / 1.45, edge, r.name, true});
        }
        // Explicit sizing fields require every operand
        // separately, including the volume removed by a Boolean difference.
        if (memberships) {
            // The footprint cuts extend through the grid for conformity.
            // Restrict sizing to the part between the end caps.
            for (auto &field : fields)
                if (field.region == r.name && r.callback)
                    field.distance = [d = field.distance, lo = r.lower[2], hi = r.upper[2]](const Point &p) {
                        return std::max({d(p), lo - p.z(), p.z() - hi});
                    };
            continue;
        }
        const double half =
            0.5 *
            (Eigen::Map<const Point>(r.upper.data()) - Eigen::Map<const Point>(r.lower.data())).minCoeff();
        fields.push_back({r.distance, half / 4, half, r.name, false});
    }
    // Near two facing spheres, the separation grows quadratically with
    // tangential distance. Keep the extra resolution local to that neck.
    if (intervals_ > 1) {
        for (size_t i = 0; i < regions_.size(); ++i) {
            const auto &a = regions_[i];
            if (a.radius <= 0)
                continue;
            const Point first = Eigen::Map<const Point>(a.lower.data()).array() + a.radius;
            for (size_t j = 0; j < i; ++j) {
                const auto &b = regions_[j];
                if (b.radius <= 0)
                    continue;
                const Point second = Eigen::Map<const Point>(b.lower.data()).array() + b.radius;
                const Point delta = second - first;
                const double distance = delta.norm(), gap = distance - a.radius - b.radius;
                if (gap <= 1e-10 * distance || gap >= std::min({a.radius, b.radius, resolution}))
                    continue;
                const Point center = first + ((a.radius + 0.5 * gap) / distance) * delta;
                const double neck = std::sqrt(gap * std::min(a.radius, b.radius));
                fields.push_back({[center, neck](const Point &p) { return (p - center).norm() - neck; },
                                  gap / intervals_,
                                  neck,
                                  {},
                                  false});
            }
        }
    }
    std::array<std::vector<double>, 3> axes;
    std::array<int, 3> shape;
    for (int a = 0; a < 3; ++a) {
        std::vector<double> cuts{lower_[a], upper_[a]};
        for (const auto &region : regions_) {
            if (region.radius || region.fitted)
                continue;
            cuts.push_back(region.lower[a]);
            cuts.push_back(region.upper[a]);
        }
        // Resolve narrow planar gaps along their normal only. Layer cuts
        // are inserted afterwards to avoid recursively subdividing them.
        if (intervals_ > 1) {
            std::sort(cuts.begin(), cuts.end());
            const size_t count = cuts.size();
            for (size_t i = 1; i < count; ++i) {
                const double left = cuts[i - 1], length = cuts[i] - left;
                if (length > 0 && length < base[a] * intervals_)
                    for (int j = 1; j < intervals_; ++j)
                        cuts.push_back(left + length * j / intervals_);
            }
        }
        cuts.insert(cuts.end(), layers_[a].begin(), layers_[a].end());
        if (a == 2)
            for (double z : planes) {
                if (!(z >= lower_[2] && z <= upper_[2]))
                    throw std::invalid_argument("Plane outside sample");
                cuts.push_back(z);
            }
        std::sort(cuts.begin(), cuts.end());
        auto &axis = axes[a];
        axis.push_back(lower_[a]);
        const double tolerance =
            64 * std::numeric_limits<double>::epsilon() * std::max(std::abs(lower_[a]), std::abs(upper_[a]));
        for (double end : cuts) {
            const double start = axis.back();
            if (end - start <= tolerance) {
                if (end == upper_[a])
                    axis.back() = end;
                continue;
            }
            double spacing = base[a];
            for (const auto &item : spacing_) {
                const auto &region = find(item.first);
                if (start >= region.lower[a] - tolerance && end <= region.upper[a] + tolerance)
                    spacing = std::min(spacing, item.second[a]);
            }
            const double intervals = std::max(1.0, std::ceil((end - start) / spacing - 1e-12));
            if (intervals + axis.size() - 1 > remaining)
                throw std::overflow_error("Mesh resolution is too fine");
            for (int i = 1; i < intervals; ++i)
                axis.push_back(start + (end - start) * (i / intervals));
            axis.push_back(end);
        }
        if (axis.size() < 2)
            throw std::invalid_argument("Sample extent is below coordinate precision");
        shape[a] = static_cast<int>(axis.size());
        remaining /= shape[a] - 1;
    }
    auto [grid, connectivity] = Space::lattice(shape);
    for (int i = 0; i < grid.rows(); ++i)
        for (int a = 0; a < 3; ++a)
            grid(i, a) = axes[a][int(grid(i, a))];
    Grid work(grid, connectivity);
    work.max_cells = limit;
    grid.resize(0, 3);
    connectivity.resize(0, 4);
    auto &points = work.points;
    auto &cells = work.cells;
    auto &labels = work.labels;
    // The enclosing ball catches small objects even if no vertex lies inside.
    // Bisect only marked edges and their incident cells, never entire planes.
    for (int level = 0; !fields.empty(); ++level) {
        std::vector<Edge> marked(cells.size(), {-1, -1});
        parallel(cells.size(), callbacks ? 1 : workers, [&](int t) {
            const auto &c = cells[t];
            auto [edge, h] = work.longest(c);
            Point center = Point::Zero();
            for (auto v : c)
                center += 0.25 * points[v];
            double bound = 0;
            for (auto v : c)
                bound = std::max(bound, (points[v] - center).norm());
            for (auto &field : fields) {
                if (field.spacing >= resolution || h <= 1.45 * field.spacing * (1 + 1e-10))
                    continue;
                double gap = std::max(0., field.distance(center) - bound);
                if (gap > field.transition)
                    continue;
                double target = field.spacing;
                if (field.transition > 0)
                    target += (resolution - field.spacing) * gap / field.transition;
                if (h > 1.45 * target * (1 + 1e-10)) {
                    marked[t] = edge;
                    break;
                }
            }
        });
        if (std::none_of(marked.begin(), marked.end(), [](Edge e) { return e.first >= 0; }))
            break;
        if (level >= 90)
            throw ConvergenceError("Local refinement failed to converge");
        work.split(marked);
    }
    // Snap near-surface nodes before cutting. Keep planar interfaces and
    // previously fitted surfaces fixed, and reject inverted or distorted stars.
    std::vector<bool> fixed(points.size()), lateral_fixed(points.size());
    for (size_t i = 0; i < points.size(); ++i)
        for (int a = 0; a < 3; ++a) {
            fixed[i] = fixed[i] || points[i][a] == lower_[a] || points[i][a] == upper_[a];
            if (!layers_[a].empty())
                fixed[i] = fixed[i] ||
                           std::find(layers_[a].begin(), layers_[a].end(), points[i][a]) != layers_[a].end();
            if (a == 2)
                fixed[i] = fixed[i] || std::find(planes.begin(), planes.end(), points[i][2]) != planes.end();
            for (auto &r : regions_)
                if (!r.radius && !r.fitted)
                    fixed[i] = fixed[i] || points[i][a] == r.lower[a] || points[i][a] == r.upper[a];
            if (a == 1)
                lateral_fixed[i] = fixed[i];
        }
    int number = 0;
    for (const auto &region : regions_) {
        ++number;
        const int label = memberships ? (1 << (number - 1)) : number;
        const Point low = Eigen::Map<const Point>(region.lower.data());
        const Point high = Eigen::Map<const Point>(region.upper.data());
        if (region.radius || region.fitted) {
            // Circular sidewalls extend through the end planes. Project only
            // in XY so that near-vertex cuts do not leave needles on every layer.
            const bool radial = region.circular_footprint && optimize > 0;
            if (!region.callback || radial) {
                Point center = (low + high) / 2;
                double scale = (high - low).minCoeff() / 2;
                if (radial)
                    scale = (high.x() - low.x()) / 2;
                std::vector<std::vector<int>> star(points.size());
                for (int t = 0; t < int(cells.size()); ++t)
                    for (int v : cells[t])
                        star[v].push_back(t);
                for (size_t i = 0; i < points.size(); ++i) {
                    if (radial ? lateral_fixed[i] : fixed[i])
                        continue;
                    Point old = points[i], offset = old - center;
                    Point proposed = old;
                    if (radial) {
                        if (offset.head<2>().norm() == 0)
                            continue;
                        proposed.head<2>() = center.head<2>() + scale * offset.head<2>().normalized();
                    } else if (region.radius) {
                        if (offset.norm() == 0)
                            continue;
                        proposed = center + region.radius * offset.normalized();
                    } else {
                        // Project onto smooth patches only. At a corner the
                        // gradient can be ambiguous, so keep the original cut.
                        double d = region.distance(old);
                        if (std::abs(d) > 0.1 * scale)
                            continue;
                        for (int step = 0; step < 4 && std::abs(d) > 1e-10 * scale; ++step) {
                            Point grad;
                            for (int a = 0; a < 3; ++a) {
                                Point shift = Point::Unit(a) * (scale * 1e-6);
                                grad[a] =
                                    (region.distance(proposed + shift) - region.distance(proposed - shift)) /
                                    (2e-6 * scale);
                            }
                            if (grad.squaredNorm() < 0.25)
                                break;
                            proposed -= d * grad / grad.squaredNorm();
                            d = region.distance(proposed);
                        }
                        if (std::abs(d) > 1e-10 * scale)
                            continue;
                    }
                    double delta = (proposed - old).norm();
                    if (delta > (radial ? 0.05 : 0.1) * scale)
                        continue;
                    bool valid = true;
                    if (radial) {
                        for (const auto &other : regions_) {
                            if (&other == &region || (other.callback && !other.circular_footprint))
                                continue;
                            if ((other.radius || other.fitted) &&
                                other.distance(old) * other.distance(proposed) <= 0) {
                                valid = false;
                                break;
                            }
                        }
                        if (!valid)
                            continue;
                    }
                    for (int t : star[i]) {
                        auto &c = cells[t];
                        double det = work.determinant(c);
                        for (int v : c)
                            if (v != int(i) && delta > 0.25 * (old - points[v]).norm())
                                valid = false;
                        if (!valid)
                            break;
                        points[i] = proposed;
                        double ratio = work.determinant(c) / det;
                        points[i] = old;
                        if (ratio < 0.5 || ratio > 1.5) {
                            valid = false;
                            break;
                        }
                    }
                    if (valid)
                        points[i] = proposed;
                }
            }
            fit_surface(work, region.distance, (high - low).minCoeff() / 2, label,
                        region.callback ? 1 : workers, memberships != nullptr);
            // Snapping can replace several short chords with a long one.
            // Recover curvature on isolated round walls by bisecting the
            // complete edge star. Each accepted split stays within budget.
            // Avoid projecting through a second surface when footprints
            // intersect. A shared cross section must be fitted jointly.
            const bool isolated =
                radial && std::all_of(regions_.begin(), regions_.end(), [&](const Region &r) {
                    return &r == &region || r.upper[0] < low.x() || r.lower[0] > high.x() ||
                           r.upper[1] < low.y() || r.lower[1] > high.y();
                });
            if (isolated) {
                const Point center = (low + high) / 2;
                const double radius = (high.x() - low.x()) / 2;
                double target = std::min(base[0], base[1]);
                for (const auto &field : fields)
                    if (field.region == region.name)
                        target = std::min(target, field.spacing);
                // Two independent sets allow adjacent long edges to be
                // revisited with fresh incidence after the first split.
                const double chord = target / std::sqrt(2.);
                for (int pass = 0; pass < 2; ++pass) {
                    std::vector<bool> surface(points.size());
                    for (size_t i = 0; i < points.size(); ++i)
                        surface[i] = std::abs(region.distance(points[i])) < radius * 1e-8;

                    std::map<Edge, std::vector<int>> rings;
                    for (int t = 0; t < int(cells.size()); ++t) {
                        const auto &c = cells[t];
                        for (int i = 0; i < 4; ++i)
                            if (surface[c[i]])
                                for (int j = 0; j < i; ++j)
                                    if (surface[c[j]] &&
                                        (points[c[i]] - points[c[j]]).head<2>().norm() > chord)
                                        rings[std::minmax(c[i], c[j])].push_back(t);
                    }
                    std::vector<bool> used(cells.size());
                    std::vector<Edge> candidates;
                    for (const auto &item : rings)
                        candidates.push_back(item.first);
                    std::stable_sort(candidates.begin(), candidates.end(), [&](Edge a, Edge b) {
                        return (points[a.first] - points[a.second]).head<2>().squaredNorm() >
                               (points[b.first] - points[b.second]).head<2>().squaredNorm();
                    });
                    for (const auto &edge : candidates) {
                        const auto &ring = rings.at(edge);
                        const auto [a, b] = edge;
                        if (cells.size() + ring.size() > work.max_cells ||
                            std::any_of(ring.begin(), ring.end(), [&](int t) { return used[t]; }))
                            continue;
                        bool inside = false, outside = false;
                        for (int t : ring) {
                            const bool member = memberships ? (labels[t] & label) != 0 : labels[t] == label;
                            inside |= member;
                            outside |= !member;
                        }
                        if (!inside || !outside)
                            continue;
                        Point midpoint = (points[a] + points[b]) / 2;
                        auto offset = (midpoint - center).head<2>().eval();
                        if (offset.norm() < radius * 0.8)
                            continue;
                        midpoint.head<2>() = center.head<2>() + radius * offset.normalized();
                        const int node = int(points.size());
                        points.push_back(midpoint);
                        bool valid = true;
                        for (int t : ring) {
                            const double det = work.determinant(cells[t]);
                            for (int endpoint : {a, b}) {
                                Tet child = cells[t];
                                std::replace(child.begin(), child.end(), endpoint, node);
                                if (work.determinant(child) / det < 0.2 || work.quality(child) < 0.12)
                                    valid = false;
                            }
                        }
                        if (!valid) {
                            points.pop_back();
                            continue;
                        }
                        for (int t : ring) {
                            used[t] = true;
                            Tet other = cells[t];
                            std::replace(cells[t].begin(), cells[t].end(), a, node);
                            std::replace(other.begin(), other.end(), b, node);
                            cells.push_back(other);
                            labels.push_back(labels[t]);
                        }
                    }
                }
            }
            fixed.resize(points.size(), true);
            lateral_fixed.resize(points.size(), true);
            for (size_t i = 0; i < points.size(); ++i)
                if (std::abs(region.distance(points[i])) < 1e-8 * (high - low).minCoeff())
                    lateral_fixed[i] = fixed[i] = true;
        } else {
            // All box planes were inserted before tetrahedralization.
            for (size_t t = 0; t < cells.size(); ++t) {
                Point center = Point::Zero();
                for (int vertex : cells[t])
                    center += 0.25 * points[vertex];
                if ((center.array() >= low.array()).all() && (center.array() <= high.array()).all())
                    labels[t] = memberships ? labels[t] | label : label;
            }
        }
    }
    // Give each slab a temporary material identity. Both vertex relocation
    // and cavity flips then respect end caps and prescribed wall layers.
    auto cuts = layers_;
    cuts[2].insert(cuts[2].end(), planes.begin(), planes.end());
    if (optimize && (!cuts[0].empty() || !cuts[1].empty() || !cuts[2].empty())) {
        for (auto &axis : cuts)
            std::sort(axis.begin(), axis.end());
        std::map<std::array<int, 4>, int> partitions;
        std::vector<int> original;
        for (size_t t = 0; t < cells.size(); ++t) {
            Point center = Point::Zero();
            for (int v : cells[t])
                center += points[v] * 0.25;
            std::array<int, 4> key{labels[t]};
            for (int a = 0; a < 3; ++a)
                key[a + 1] =
                    int(std::upper_bound(cuts[a].begin(), cuts[a].end(), center[a]) - cuts[a].begin());
            auto [entry, fresh] = partitions.emplace(key, int(original.size()));
            if (fresh)
                original.push_back(labels[t]);
            labels[t] = entry->second;
        }
        work.optimize(optimize);
        for (int &label : labels)
            label = original[label];
    } else {
        work.optimize(optimize);
    }
    // Background may be fully occupied. A named material disappearing
    // altogether means the requested model cannot be used as specified.
    // Membership masks are Boolean operands, not final material labels.
    if (!memberships && !regions_.empty()) {
        std::vector<bool> present(regions_.size() + 1);
        for (int label : labels)
            present[label] = true;
        for (size_t i = 0; i < regions_.size(); ++i)
            if (!present[i + 1])
                throw std::invalid_argument("No cells remain for region '" + regions_[i].name +
                                            "'. Check overlap precedence and refine the interface.");
    }
    auto [x, c] = work.arrays();
    // The final arrays own the coordinates and connectivity from here.
    std::vector<Point>().swap(points);
    std::vector<Tet>().swap(cells);
    Space space(std::move(x), std::move(c), workers);
    if (memberships)
        *memberships = std::move(labels);
    else
        space.labels_ = Eigen::Map<const Eigen::VectorXi>(labels.data(), labels.size());
    for (const auto &region : regions_)
        space.names_.push_back(region.name);
    return space;
}

Eigen::VectorXi Space::face_indices(const std::string &name) const {
    const auto axis = std::string("xyz").find(name.empty() ? '?' : name[0]);
    if (axis >= static_cast<size_t>(points_.cols()) || (name.substr(1) != "_min" && name.substr(1) != "_max"))
        throw std::invalid_argument("Expected a bounding face such as z_min");
    const double value =
        name.substr(1) == "_min" ? points_.col(axis).minCoeff() : points_.col(axis).maxCoeff();
    Eigen::VectorXi rows(facets_.rows());
    int n = 0;
    for (int f = 0; f < facets_.rows(); ++f) {
        bool on_face = true;
        for (int j = 0; j < facets_.cols(); ++j)
            on_face &= points_(facets_(f, j), axis) == value;
        if (on_face)
            rows[n++] = f;
    }
    return rows.head(n);
}
} // namespace optifem
