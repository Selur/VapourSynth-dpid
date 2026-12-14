// NEON kernels (AArch64): 4 lanes.
#include <arm_neon.h>

#include "Kernels.hpp"

namespace dpid {
namespace neon {
namespace {

constexpr int N = 4;
using F = float32x4_t;

inline F zero() { return vdupq_n_f32(0.f); }
inline F set1(float v) { return vdupq_n_f32(v); }
inline F load(const float * p) { return vld1q_f32(p); }
inline void store(float * p, F v) { vst1q_f32(p, v); }
inline F add(F a, F b) { return vaddq_f32(a, b); }
inline F sub(F a, F b) { return vsubq_f32(a, b); }
inline F mul(F a, F b) { return vmulq_f32(a, b); }
inline F div(F a, F b) { return vdivq_f32(a, b); }
inline F absf(F a) { return vabsq_f32(a); }
inline F andf(F a, F m) { return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(m))); }
inline F loadMask(const int32_t * p) { return vreinterpretq_f32_s32(vld1q_s32(p)); }
// a where s == 0, else b
inline F selectZero(F s, F a, F b) { return vbslq_f32(vceqq_f32(s, vdupq_n_f32(0.f)), a, b); }
inline F lutLookup(const float * lut, F d, float lutMax) {
    int32_t i[N];
    vst1q_s32(i, vcvtq_s32_f32(vminq_f32(vmulq_f32(d, vdupq_n_f32(16.f)), vdupq_n_f32(lutMax))));
    const float v[N] = {lut[i[0]], lut[i[1]], lut[i[2]], lut[i[3]]};
    return vld1q_f32(v);
}

}
}
}

#define DPID_NS neon
#include "kernels_impl.hpp"

dpid::KernelSet dpid::kernelsNeon() { return neon::kernels(); }
