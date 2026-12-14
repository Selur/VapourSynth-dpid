// Plane kernels for one instruction set. The including file defines the vector type F (N float lanes) and its
// operations in namespace dpid::DPID_NS, then includes this file. Internal linkage only: code built with wider
// instruction sets must never be merged into another tier by the linker.
// Every lane is one output column and runs the operations of the C++ path in the same order, so results are identical.
#pragma once

#include <cstdint>
#include <type_traits>

#include "Kernels.hpp"

namespace dpid {
namespace DPID_NS {
namespace {

// Local helpers instead of std::min / std::max: no template copy built for this tier may reach another one.
inline int imin(int a, int b) { return b < a ? b : a; }
inline int imax(int a, int b) { return a < b ? b : a; }

// RemoveGrain(11) of the downscaled clip for one output row, same summation order as the C++ path.
template<typename T>
void avgRow(const PlaneJob & J, int y, float * avg) {
    const T * down = static_cast<const T *>(J.down);
    const T * r0 = down + imax(y - 1, 0) * J.down_stride;
    const T * r1 = down + y * J.down_stride;
    const T * r2 = down + imin(y + 1, J.dst_h - 1) * J.down_stride;
    const int w = J.dst_w;
    for (int x = 0; x < w; x++) {
        const int xl = x > 0 ? x - 1 : 0;
        const int xr = x < w - 1 ? x + 1 : w - 1;
        if constexpr (std::is_integral_v<T>) {
            // Integer sums stay below 2^24, so the float sum of the C++ path is exact as well.
            const int s = r0[xl] + 2 * r0[x] + r0[xr] + 2 * r1[xl] + 4 * r1[x] + 2 * r1[xr] + r2[xl] + 2 * r2[x] + r2[xr];
            avg[x] = static_cast<float>(s) / 16.f;
        } else {
            float a = 0.f;
            a += r0[xl];
            a += r0[x] * 2.f;
            a += r0[xr];
            a += r1[xl] * 2.f;
            a += r1[x] * 4.f;
            a += r1[xr] * 2.f;
            a += r2[xl];
            a += r2[x] * 2.f;
            a += r2[xr];
            avg[x] = a / 16.f;
        }
    }
    for (int x = w; x < J.pad_w; x++)
        avg[x] = 0.f;
}

template<typename T>
void plane(const PlaneJob & J) {
    const T * src = static_cast<const T *>(J.src);
    T * dst = static_cast<T *>(J.dst);
    alignas(64) float pf[N];
    alignas(64) float tf[N];
    const float lutMax = static_cast<float>(J.lut_max);

    for (int y = 0; y < J.dst_h; y++) {
        avgRow<T>(J, y, J.avg);
        const float sy = J.sy[y];
        const float ey = J.ey[y];
        T * drow = dst + y * J.dst_stride;

        for (int x0 = 0; x0 < J.dst_w; x0 += N) {
            int gw = 0;
            for (int g = x0 / 4; g < (x0 + N) / 4; g++)
                gw = imax(gw, J.group_w[g]);

            const F av = load(J.avg + x0);
            F sp = zero();
            F sw = zero();

            for (int iy = J.syr[y]; iy < J.eyr[y]; iy++) {
                const float fy = static_cast<float>(iy);
                const F vt = set1(fy < sy ? 1.0f - (sy - fy) : 1.0f);
                const F vb = set1((fy + 1.0f) > ey ? ey - fy : 1.0f);
                const T * row = src + iy * J.src_stride;

                for (int k = 0; k < gw; k++) {
                    const int off = k * J.pad_w + x0;
                    const int32_t * ix = J.idx + off;
                    for (int l = 0; l < N; l++)
                        pf[l] = static_cast<float>(row[ix[l]]);
                    F p = load(pf);
                    const F d = absf(sub(av, p));

                    F w;
                    if (J.lambda_one) {
                        w = d;
                    } else if (J.lut) {
                        w = lutLookup(J.lut, d, lutMax);
                    } else {
                        store(tf, d);
                        for (int l = 0; l < N; l++)
                            tf[l] = rangeWeight(tf[l], J.lambda);
                        w = load(tf);
                    }

                    w = mul(w, load(J.hl + off));
                    w = mul(w, load(J.hr + off));
                    w = mul(w, vt);
                    w = mul(w, vb);
                    const F m = loadMask(J.mask + off);
                    w = andf(w, m);
                    p = andf(p, m);
                    sp = add(sp, mul(w, p));
                    sw = add(sw, w);
                }
            }

            store(tf, selectZero(sw, av, div(sp, sw)));
            const int n = imin(N, J.dst_w - x0);
            for (int l = 0; l < n; l++)
                drow[x0 + l] = static_cast<T>(tf[l]);
        }
    }
}

}

KernelSet kernels() {
    return {plane<uint8_t>, plane<uint16_t>, plane<float>};
}

}
}
