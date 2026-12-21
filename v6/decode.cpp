// Origami 6. Ogni blocco di 64 pesi usa un codice da 3, 4, 6 o 8 bit.
// Gli offset sono in byte e non richiedono padding, neanche sull'ultima riga.
#include <cstdint>
#include <cstddef>
#include <cstring>
#if defined(__AVX512F__) && defined(__AVX512BW__) && !defined(LINEAR_PORTABLE)
# include <immintrin.h>
# define OQ6_AVX512
#endif

namespace {
using U8 = std::uint8_t;
using U32 = std::uint32_t;
using Sz = std::size_t;
constexpr int bytes[4] = {24,32,48,64};

#ifdef OQ6_AVX512
inline __m512i pairs(const U8 *p) {
    // I due bit di ogni peso si ripetono ogni 16 posizioni.
    const auto t = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
    // Coppie di interi a 16 bit con shift 0, 2, 4 e 6 in ogni corsia da 128 bit.
    constexpr int a=2|(2<<16), b=4|(4<<16), c=6|(6<<16);
    const auto shift = _mm512_set_epi32(c,c,c,c, b,b,b,b, a,a,a,a, 0,0,0,0);
    return _mm512_and_si512(_mm512_srlv_epi16(t,shift),_mm512_set1_epi8(3));
}

inline __m512i nibbles(const U8 *p) {
    const auto a = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
    const auto b = _mm512_mask_srli_epi16(a,0xffff0000,a,4);
    return _mm512_and_si512(b,_mm512_set1_epi8(15));
}

inline __m512i unpack(const U8 *p, const unsigned tag) {
    if (tag == 0) {
        std::uint64_t high;
        std::memcpy(&high,p+16,8);
        const auto v = pairs(p);
        return _mm512_mask_sub_epi8(v,~high,v,_mm512_set1_epi8(4));
    }
    if (tag == 1) return _mm512_sub_epi8(nibbles(p),_mm512_set1_epi8(8));
    if (tag == 2) {
        const auto v = _mm512_or_si512(nibbles(p),_mm512_slli_epi16(pairs(p+32),4));
        return _mm512_sub_epi8(v,_mm512_set1_epi8(32));
    }
    return _mm512_xor_si512(_mm512_loadu_si512(p),_mm512_set1_epi8(-128));
}
inline __m512 floats(__m128i x) {
    return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(x));
}
#else
inline int code(const U8 *p, unsigned tag, int k) {
    if(tag==3) return int(p[k])-128;
    if(tag==0) {
        int lo=(p[k%16]>>(2*(k/16)))&3;
        return lo+4*((p[16+k/8]>>(k%8))&1)-4;
    }
    int lo=(p[k%32]>>(4*(k/32)))&15;
    if(tag==1) return lo-8;
    return lo+16*((p[32+k%16]>>(2*(k/16)))&3)-32;
}
#endif

template<bool Dense>
inline void row(Sz groups, const U8 *__restrict__ p, const U8 *__restrict__ tags,
                const U8 *__restrict__ scales, const float *__restrict__ lut,
                const float *__restrict__ x, float *__restrict__ out) {
#ifdef OQ6_AVX512
    auto sum = _mm512_setzero_ps();
#else
    float sum = 0;
#endif
    for(Sz j=0;j<groups;++j) {
        unsigned tag = (tags[j/4] >> (2*(j%4)))&3;
        auto scale = lut[tag*256+scales[j]];
#ifdef OQ6_AVX512
        const auto gain = _mm512_set1_ps(scale);
        const auto q = unpack(p,tag);
        const auto a = floats(_mm512_castsi512_si128(q));
        const auto b = floats(_mm512_extracti32x4_epi32(q,1));
        const auto c = floats(_mm512_extracti32x4_epi32(q,2));
        const auto d = floats(_mm512_extracti32x4_epi32(q,3));
        if constexpr(Dense) {
            _mm512_storeu_ps(out+64*j,_mm512_mul_ps(a,gain));
            _mm512_storeu_ps(out+64*j+16,_mm512_mul_ps(b,gain));
            _mm512_storeu_ps(out+64*j+32,_mm512_mul_ps(c,gain));
            _mm512_storeu_ps(out+64*j+48,_mm512_mul_ps(d,gain));
        } else {
            auto ab=_mm512_mul_ps(a,_mm512_loadu_ps(x+64*j));
            auto cd=_mm512_mul_ps(c,_mm512_loadu_ps(x+64*j+32));
            ab=_mm512_fmadd_ps(b,_mm512_loadu_ps(x+64*j+16),ab);
            cd=_mm512_fmadd_ps(d,_mm512_loadu_ps(x+64*j+48),cd);
            sum=_mm512_fmadd_ps(_mm512_add_ps(ab,cd),gain,sum);
        }
#else
        float partial=0;
        for(int k=0;k<64;++k) {
            const float q=float(code(p,tag,k));
            if constexpr(Dense) out[64*j+k]=q*scale;
            else partial+=x[64*j+k]*q;
        }
        if constexpr(!Dense) sum+=partial*scale;
#endif
        p+=bytes[tag];
    }
    if constexpr(!Dense) {
#ifdef OQ6_AVX512
        *out=_mm512_reduce_add_ps(sum);
#else
        *out=sum;
#endif
    }
}

// Il chiamante verifica dimensioni, indici, offset e tag prima di entrare nel kernel.
template<bool Dense>
void run(int count,int n,const U8 *q,const U32 *offsets,const U8 *tags,
         const U8 *scales,const float *lut,const float *x,float *out,
         const U32 *ids,int threads) {
    const Sz groups=n/64, stride=(groups+3)/4;
    const Sz pitch=Dense?Sz(n):1;
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(threads>1 && count>=threads) num_threads(threads)
    #endif
    for(int i=0;i<count;++i) {
        const Sz r=ids?ids[i]:i;
        row<Dense>(groups,q+offsets[r],tags+r*stride,scales+r*groups,lut,x,out+Sz(i)*pitch);
    }
}
}
extern "C" void oq6mv(int m,int n,const U8 *q,const U32 *offsets,const U8 *tags,
                       const U8 *scales,const float *lut,const float *x,float *out,int threads) {
    run<false>(m,n,q,offsets,tags,scales,lut,x,out,nullptr,threads);
}
extern "C" void oq6dense(int count,int n,const U8 *q,const U32 *offsets,const U8 *tags,
                          const U8 *scales,const float *lut,const U32 *ids,float *out,int threads) {
    run<true>(count,n,q,offsets,tags,scales,lut,nullptr,out,ids,threads);
}
