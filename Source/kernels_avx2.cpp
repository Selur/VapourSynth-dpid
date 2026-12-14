// AVX2 kernels: 8 lanes; meson.build passes the compiler flags.
#include <immintrin.h>

#include "Kernels.hpp"

namespace dpid {
namespace avx2 {
namespace {

constexpr int N = 8;
using F = __m256;

inline F zero() { return _mm256_setzero_ps(); }
inline F set1(float v) { return _mm256_set1_ps(v); }
inline F load(const float * p) { return _mm256_load_ps(p); }
inline void store(float * p, F v) { _mm256_store_ps(p, v); }
inline F add(F a, F b) { return _mm256_add_ps(a, b); }
inline F sub(F a, F b) { return _mm256_sub_ps(a, b); }
inline F mul(F a, F b) { return _mm256_mul_ps(a, b); }
inline F div(F a, F b) { return _mm256_div_ps(a, b); }
inline F absf(F a) { return _mm256_andnot_ps(_mm256_set1_ps(-0.f), a); }
inline F andf(F a, F m) { return _mm256_and_ps(a, m); }
inline F loadMask(const int32_t * p) { return _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i *>(p))); }
// a where s == 0, else b
inline F selectZero(F s, F a, F b) { return _mm256_blendv_ps(b, a, _mm256_cmp_ps(s, _mm256_setzero_ps(), _CMP_EQ_OQ)); }
inline F lutLookup(const float * lut, F d, float lutMax) {
    const __m256i i = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_mul_ps(d, _mm256_set1_ps(16.f)), _mm256_set1_ps(lutMax)));
    return _mm256_i32gather_ps(lut, i, 4);
}

}
}
}

#define DPID_NS avx2
#include "kernels_impl.hpp"

dpid::KernelSet dpid::kernelsAvx2() { return avx2::kernels(); }
