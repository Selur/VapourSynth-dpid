// Plane job shared by the C++ path and the SIMD kernels.
#pragma once

#include <cstddef>
#include <cstdint>

namespace dpid {

enum class Isa { C, SSE2, AVX2, NEON };

// Geometry and tables of one plane; Source.cpp fills it, the kernels only read it.
struct PlaneJob {
    const void * src;
    ptrdiff_t src_stride; // in samples
    const void * down;
    ptrdiff_t down_stride;
    void * dst;
    ptrdiff_t dst_stride;
    int src_w, src_h, dst_w, dst_h;

    // Per output row: window rows [syr, eyr) and the exact borders sy, ey.
    const int * syr;
    const int * eyr;
    const float * sy;
    const float * ey;

    // Per window column k and output column x, at [k * pad_w + x]: source column, left and right
    // border factors, and a lane mask (all ones while k is inside the window of x).
    int pad_w; // dst_w rounded up to 8
    int max_w; // widest window
    const int32_t * idx;
    const float * hl;
    const float * hr;
    const int32_t * mask;
    const int * group_w; // widest window per group of 4 output columns

    // Range kernel: lut[16 * distance] for integer input, else pow(distance, lambda); lambda == 1 needs neither.
    const float * lut;
    int lut_max;
    float lambda;
    bool lambda_one;

    float * avg; // pad_w floats, kernel workspace
};

using PlaneFn = void (*)(const PlaneJob & job);

struct KernelSet {
    PlaneFn u8, u16, f32;
};

float rangeWeight(float distance, float lambda);

bool selectIsa(int opt, Isa * isa);

#if defined(DPID_X86)
KernelSet kernelsSse2();
KernelSet kernelsAvx2();
#elif defined(DPID_NEON)
KernelSet kernelsNeon();
#endif

}
