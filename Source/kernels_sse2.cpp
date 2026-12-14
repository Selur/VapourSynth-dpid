// SSE2 kernels: 4 lanes; meson.build passes the compiler flags.
#include <emmintrin.h>

#include "Kernels.hpp"

namespace dpid {
namespace sse2 {
namespace {

constexpr int N = 4;
using F = __m128;

inline F zero() { return _mm_setzero_ps(); }
inline F set1(float v) { return _mm_set1_ps(v); }
inline F load(const float * p) { return _mm_load_ps(p); }
inline void store(float * p, F v) { _mm_store_ps(p, v); }
inline F add(F a, F b) { return _mm_add_ps(a, b); }
inline F sub(F a, F b) { return _mm_sub_ps(a, b); }
inline F mul(F a, F b) { return _mm_mul_ps(a, b); }
inline F div(F a, F b) { return _mm_div_ps(a, b); }
inline F absf(F a) { return _mm_andnot_ps(_mm_set1_ps(-0.f), a); }
inline F andf(F a, F m) { return _mm_and_ps(a, m); }
inline F loadMask(const int32_t * p) { return _mm_castsi128_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(p))); }
// a where s == 0, else b
inline F selectZero(F s, F a, F b) {
    const F z = _mm_cmpeq_ps(s, _mm_setzero_ps());
    return _mm_or_ps(_mm_and_ps(z, a), _mm_andnot_ps(z, b));
}
inline F lutLookup(const float * lut, F d, float lutMax) {
    alignas(16) int32_t i[N];
    _mm_store_si128(reinterpret_cast<__m128i *>(i), _mm_cvttps_epi32(_mm_min_ps(_mm_mul_ps(d, _mm_set1_ps(16.f)), _mm_set1_ps(lutMax))));
    return _mm_setr_ps(lut[i[0]], lut[i[1]], lut[i[2]], lut[i[3]]);
}

}
}
}

#define DPID_NS sse2
#include "kernels_impl.hpp"

dpid::KernelSet dpid::kernelsSse2() { return sse2::kernels(); }
