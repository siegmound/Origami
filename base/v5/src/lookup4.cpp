// Decode dei residui INT4 in blocchi da 64 valori con un indice di scala per blocco.
// Il primo valore occupa il nibble basso. I codici sono traslati di +8.
#include <cstdint>
#include <cstddef>
#if defined(__AVX512F__) && defined(__AVX512BW__) && !defined(LINEAR_PORTABLE)
#include <immintrin.h>
#define TABLE4_AVX512 1
#endif

namespace {
using U8=std::uint8_t;
#ifdef TABLE4_AVX512
inline __m512i unpack4(const U8 *block) {
    auto u=_mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(block)));
    auto hl=_mm512_and_si512(_mm512_or_si512(u,_mm512_slli_epi16(u,4)),_mm512_set1_epi16(0x0f0f));
    return _mm512_sub_epi8(hl,_mm512_set1_epi8(8));
}
inline __m512 to_float(__m128i x) {
    return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(x));
}
#endif

template<bool DENSE>
inline void table4row(int n,const U8 *__restrict__ w,const U8 *__restrict__ indices,
                      const float *__restrict__ lut,const float *__restrict__ x,
                      float *__restrict__ out) {
#ifdef TABLE4_AVX512
    __m512 sum=_mm512_setzero_ps();
#else
    float sum=0;
#endif
    for(int j=0;j<n;j+=64,w+=32) {
        const float f=lut[*indices++];
#ifdef TABLE4_AVX512
        const __m512 gain=_mm512_set1_ps(f);
        const __m512i q=unpack4(w);
        const __m512 v0=to_float(_mm512_castsi512_si128(q));
        const __m512 v1=to_float(_mm512_extracti32x4_epi32(q,1));
        const __m512 v2=to_float(_mm512_extracti32x4_epi32(q,2));
        const __m512 v3=to_float(_mm512_extracti32x4_epi32(q,3));
        if constexpr (DENSE) {
            _mm512_storeu_ps(out+j,_mm512_mul_ps(v0,gain));
            _mm512_storeu_ps(out+j+16,_mm512_mul_ps(v1,gain));
            _mm512_storeu_ps(out+j+32,_mm512_mul_ps(v2,gain));
            _mm512_storeu_ps(out+j+48,_mm512_mul_ps(v3,gain));
        } else {
            __m512 lo=_mm512_mul_ps(v0,_mm512_loadu_ps(x+j));
            __m512 hi=_mm512_mul_ps(v2,_mm512_loadu_ps(x+j+32));
            lo=_mm512_fmadd_ps(v1,_mm512_loadu_ps(x+j+16),lo);
            hi=_mm512_fmadd_ps(v3,_mm512_loadu_ps(x+j+48),hi);
            sum=_mm512_fmadd_ps(_mm512_add_ps(lo,hi),gain,sum);
        }
#else
        float partial=0;
        for(int p=0;p<64;++p) {
            const int code=(w[p/2]>>((p%2)*4))&15;
            const float q=float(code-8);
            if constexpr (DENSE) out[j+p]=q*f;
            else partial+=q*x[j+p];
        }
        if constexpr (!DENSE) sum+=partial*f;
#endif
    }
    if constexpr (!DENSE) {
#ifdef TABLE4_AVX512
        out[0]=_mm512_reduce_add_ps(sum);
#else
        out[0]=sum;
#endif
    }
}

template<bool DENSE>
void run4table(int m,int n,const U8 *w,const U8 *indices,const float *lut,
               const float *x,float *out,int threads) {
    if(m<1 || n<1 || n%64 || !w || !indices || !lut || (!DENSE&&!x) || !out) return;
    if(threads<1) threads=1;
    const auto groups=std::size_t(n)/64;
    const auto outstride=DENSE ? std::size_t(n):std::size_t(1);
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(threads>1 && m>=threads) num_threads(threads)
    #endif
    for(int i=0;i<m;++i){
        const auto start=std::size_t(i)*groups;
        table4row<DENSE>(n,w+32*start,indices+start,lut,x,out+i*outstride);
    }
}
}
extern "C" void linear4table(int m,int n,const std::uint8_t *weight,const std::uint8_t *indices,
                             const float *lut,const float *x,float *y,int threads) {
    run4table<false>(m,n,weight,indices,lut,x,y,threads);
}
extern "C" void dense4table(int m,int n,const std::uint8_t *weight,const std::uint8_t *indices,
                            const float *lut,float *out,int threads) {
    run4table<true>(m,n,weight,indices,lut,nullptr,out,threads);
}
