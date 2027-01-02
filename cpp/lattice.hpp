#pragma once

// Caller owns all contiguous buffers. Inputs are borrowed only during this call.
// The freestanding implementation is shared with the browser's wasm32 worker.
// Output is x-fastest. First containing tetrahedron owns shared faces.
extern "C" int lattice_map(const double *points, unsigned np, const unsigned *cells, unsigned nc,
                           const double *size, unsigned nx, unsigned ny, unsigned nz,
                           unsigned *owner, float *weights) {
    if (nx < 2 || ny < 2 || nz < 2 || nx > 0x3fffffffU / ny / nz ||
        np > 0x55555555U || nc > 0x3fffffffU) return 1;
    const unsigned dims[] = {nx, ny, nz};
    for (unsigned k = 0; k < 3; ++k)
        if (!(size[k] > 0 && size[k] <= 1.e100)) return 1;
    for (unsigned i = 0; i < np * 3; ++i)
        if (!(points[i] >= -1.e100 && points[i] <= 1.e100)) return 2;
    for (unsigned i = 0; i < nc * 4; ++i)
        if (cells[i] >= np) return 2;
    for (unsigned i = 0; i < nx * ny * nz; ++i) {
        owner[i] = ~0U;
        for (unsigned k = 0; k < 4; ++k) weights[4 * i + k] = 0;
    }
    for (unsigned t = 0; t < nc; ++t) {
        const double *a = points + 3 * cells[4 * t];
        double edge[3][3], row[3][3];
        unsigned lo[3], hi[3];
        for (unsigned k = 0; k < 3; ++k) {
            double low = a[k], high = a[k];
            for (unsigned j = 0; j < 3; ++j) {
                double v = points[3 * cells[4 * t + j + 1] + k];
                edge[j][k] = v - a[k];
                if (v < low) low = v;
                if (v > high) high = v;
            }
            // Pad the bounding box to include the barycentric tolerance.
            const double pad = 4.e-8 * (high - low);
            const auto clamp = [&](double v) {
                double s = (v / size[k] + .5) * (dims[k] - 1);
                return s <= 0 ? 0U : s >= dims[k] - 1 ? dims[k] - 1 : unsigned(s);
            };
            lo[k] = clamp(low - pad);
            hi[k] = clamp(high + pad) + 1;
            if (hi[k] >= dims[k]) hi[k] = dims[k] - 1;
        }
        for (int j = 0; j < 3; ++j) {
            const double *u = edge[(j + 1) % 3], *v = edge[(j + 2) % 3];
            for (int k = 0; k < 3; ++k) {
                int p = (k + 1) % 3, q = (k + 2) % 3;
                row[j][k] = u[p] * v[q] - u[q] * v[p];
            }
        }
        double det = 0;
        for (int k = 0; k < 3; ++k) det += edge[0][k] * row[0][k];
        if (!det) continue;
        for (auto &r : row) for (double &v : r) v /= det;
        for (unsigned z = lo[2]; z <= hi[2]; ++z)
            for (unsigned y = lo[1]; y <= hi[1]; ++y)
                for (unsigned x = lo[0]; x <= hi[0]; ++x) {
                    unsigned i = (z * ny + y) * nx + x;
                    if (owner[i] != ~0U) continue;
                    double dx = size[0] * (double(x) / (nx - 1) - .5) - a[0];
                    double dy = size[1] * (double(y) / (ny - 1) - .5) - a[1];
                    double dz = size[2] * (double(z) / (nz - 1) - .5) - a[2];
                    const auto project = [&](int j) {
                        return row[j][0] * dx + row[j][1] * dy + row[j][2] * dz;
                    };
                    double b = project(0), c = project(1), d = project(2), w = 1 - b - c - d;
                    if (w >= -1.e-8 && b >= -1.e-8 && c >= -1.e-8 && d >= -1.e-8) {
                        owner[i] = t;
                        float *out = weights + 4 * i;
                        out[0] = float(w); out[1] = float(b); out[2] = float(c); out[3] = float(d);
                    }
                }
    }
    return 0;
}
