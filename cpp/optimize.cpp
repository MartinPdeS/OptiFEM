#include "adapt.hpp"
#include <algorithm>
#include <set>
namespace optifem::detail {
void Grid::optimize(int passes) {
    if (passes < 0)
        throw std::invalid_argument("Negative optimization passes");
    for (int pass = 0; pass < passes; ++pass) {
        std::vector<std::vector<int>> star(points.size());
        std::map<Face, std::vector<int>> faces;
        std::map<Edge, std::vector<int>> edges;
        for (int t = 0; t < int(cells.size()); ++t) {
            auto c = cells[t];
            for (int i = 0; i < width; ++i) {
                star[c[i]].push_back(t);
                Face face = {-1, -1, -1};
                for (int j = 1; j < width; ++j)
                    face[j - 1] = c[(i + j) % width];
                std::sort(face.begin(), face.end());
                faces[face].push_back(t);
                if (width == 4)
                    for (int j = 0; j < i; ++j)
                        edges[std::minmax(c[i], c[j])].push_back(t);
            }
        }
        std::vector<bool> fixed(points.size());
        for (auto &[f, ts] : faces)
            if (ts.size() != 2 || labels[ts[0]] != labels[ts[1]])
                for (int v : f)
                    if (v >= 0)
                        fixed[v] = true;
        for (size_t v = 0; v < points.size(); ++v) {
            if (fixed[v])
                continue;
            Point origin = points[v], target = Point::Zero();
            double worst = 1;
            std::vector<double> signs;
            int poor = 0;
            for (int t : star[v]) {
                for (int j : cells[t])
                    if (j >= 0 && j != int(v))
                        target += points[j];
                double score = quality(cells[t]);
                worst = std::min(worst, score);
                poor += score < 0.1;
                signs.push_back(determinant(cells[t]));
            }
            if (worst > .65)
                continue;
            target /= double(star[v].size() * (width - 1));
            for (double alpha : {1., .5, .25, .125}) {
                points[v] = origin + alpha * (target - origin);
                bool accept = true;
                int next_poor = 0;
                for (size_t i = 0; i < star[v].size(); ++i) {
                    auto &c = cells[star[v][i]];
                    double score = quality(c);
                    next_poor += score < 0.1;
                    if (determinant(c) * signs[i] <= 0 || score <= worst + 1e-10) {
                        accept = false;
                        break;
                    }
                }
                if (accept && next_poor <= poor)
                    break;
                points[v] = origin;
            }
        }
        if (width == 3) {
            // Exchange a shared diagonal only inside a convex quadrilateral.
            // Each triangle participates at most once per adjacency snapshot.
            std::vector<bool> used(cells.size());
            std::set<Edge> created;
            for (const auto &[face, ts] : faces) {
                if (ts.size() != 2 || used[ts[0]] || used[ts[1]] || labels[ts[0]] != labels[ts[1]])
                    continue;
                const int a = face[1], b = face[2];
                int opposite[2] = {-1, -1};
                for (int i = 0; i < 2; ++i)
                    for (int node : cells[ts[i]])
                        if (node >= 0 && node != a && node != b)
                            opposite[i] = node;
                const int u = opposite[0], v = opposite[1];
                if (u == v || u < 0 || v < 0)
                    continue;
                Tet first{u, v, a, -1}, second{v, u, b, -1};
                if (determinant(first) * determinant(second) <= 0 ||
                    determinant({a, b, u, -1}) * determinant({a, b, v, -1}) >= 0)
                    continue;
                auto &left = cells[ts[0]];
                auto &right = cells[ts[1]];
                const double before = std::min(quality(left), quality(right));
                const double q1 = quality(first), q2 = quality(second);
                if (std::min(q1, q2) <= before + 1e-10 ||
                    (q1 < 0.1) + (q2 < 0.1) > (quality(left) < 0.1) + (quality(right) < 0.1))
                    continue;
                Edge diagonal = std::minmax(u, v);
                if (faces.count({-1, diagonal.first, diagonal.second}) || !created.insert(diagonal).second)
                    continue;
                if (determinant(left) * determinant(first) < 0)
                    std::swap(first[0], first[1]);
                if (determinant(right) * determinant(second) < 0)
                    std::swap(second[0], second[1]);
                left = first;
                right = second;
                used[ts[0]] = used[ts[1]] = true;
            }
            continue;
        }
        // A 2-to-3 face flip and its inverse replace the same triangular
        // bipyramid. Accept only strictly convex, single-material cavities.
        std::vector<bool> used(cells.size()), removed(cells.size());
        std::set<Edge> created;
        auto flip = [&](const std::vector<int> &ts, Face f, Edge e) {
            for (int t : ts)
                if (used[t] || labels[t] != labels[ts[0]])
                    return;
            Tet pair[2] = {{f[0], f[1], f[2], e.first}, {f[0], f[1], f[2], e.second}};
            if (determinant(pair[0]) * determinant(pair[1]) >= 0)
                return;
            Tet triple[3];
            for (int i = 0; i < 3; ++i) {
                triple[i] = {e.first, e.second, f[i], f[(i + 1) % 3]};
                if (determinant(triple[i]) * determinant(triple[0]) <= 0)
                    return;
            }
            double q2 = std::min(quality(pair[0]), quality(pair[1]));
            double q3 = std::min({quality(triple[0]), quality(triple[1]), quality(triple[2])});
            // Do not increase the number of near-degenerate elements even
            // when the worst individual element would improve.
            int poor2 = 0, poor3 = 0;
            for (auto &c : pair)
                poor2 += quality(c) < 0.1;
            for (auto &c : triple)
                poor3 += quality(c) < 0.1;
            if (ts.size() == 2) {
                if (poor3 > poor2)
                    return;
                if (q3 <= q2 + 1e-8 || edges.count(e) || !created.insert(e).second)
                    return;
                if (cells.size() >= max_cells)
                    return;
                cells[ts[0]] = triple[0];
                cells[ts[1]] = triple[1];
                cells.push_back(triple[2]);
                labels.push_back(labels[ts[0]]);
            } else {
                if (poor2 > poor3)
                    return;
                if (q2 <= q3 + 1e-8 || faces.count(f))
                    return;
                cells[ts[0]] = pair[0];
                cells[ts[1]] = pair[1];
                removed[ts[2]] = true;
            }
            for (int t : ts)
                used[t] = true;
        };
        for (auto &[e, ts] : edges)
            if (ts.size() == 3) {
                std::set<int> ring;
                for (int t : ts)
                    for (int i : cells[t])
                        if (i != e.first && i != e.second)
                            ring.insert(i);
                if (ring.size() != 3)
                    continue;
                Face f;
                std::copy(ring.begin(), ring.end(), f.begin());
                flip(ts, f, e);
            }
        for (auto &[f, ts] : faces)
            if (ts.size() == 2 && !used[ts[0]] && !used[ts[1]]) {
                Edge e = {-1, -1};
                for (int i : cells[ts[0]])
                    if (std::find(f.begin(), f.end(), i) == f.end())
                        e.first = i;
                for (int i : cells[ts[1]])
                    if (std::find(f.begin(), f.end(), i) == f.end())
                        e.second = i;
                if (e.first > e.second)
                    std::swap(e.first, e.second);
                flip(ts, f, e);
            }
        size_t n = 0;
        for (size_t t = 0; t < cells.size(); ++t)
            if (t >= removed.size() || !removed[t]) {
                cells[n] = cells[t];
                labels[n++] = labels[t];
            }
        cells.resize(n);
        labels.resize(n);
    }
}
} // namespace optifem::detail
