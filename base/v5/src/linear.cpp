// CPU matvec for packed Qwen weights, input and output in FP32.
// g++ -std=c++17 -O3 -march=native -fopenmp -fPIC -shared linear.cpp -o linear.so
// One contiguous row per output. INT8/INT7/INT6/INT5/INT4 use one IEEE FP16 scale
// for every group of 64. No conversion buffer and no activation quantization.
#include <cstdint>
#include <cstring>
#include <cmath>
#include <limits>
#include <cstddef>
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__F16C__) && !defined(LINEAR_PORTABLE)
#include <immintrin.h>
#define LINEAR_AVX512 1
#endif

namespace {
using U8 = std::uint8_t;
using U16 = std::uint16_t;
template<int TYPE>
constexpr std::size_t bits_per = TYPE==0 ? 16 : TYPE==1 ? 8 : TYPE==2 ? 4 :
                                 TYPE==3 ? 32 : TYPE==4 ? 6 : TYPE==5 ? 5 : 7;
template<int TYPE>
constexpr bool quantized = TYPE!=0 && TYPE!=3;

#if defined(LINEAR_AVX512)
inline __m512 unpack_bf(const U16 *w) {
    auto u = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u),16));
}
inline __m512 unpack_s8(__m128i x) {
    return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(x));
}
template<int TYPE>
inline float dot(int n, const U8 *__restrict__ raw, const U16 *sc,
                 const float *__restrict__ x) {
    __m512 sum = _mm512_setzero_ps(), a=sum, b=sum, c=sum;
    for (int j=0; j<n; j+=64) {
        __m512 v0,v1,v2,v3;
        if constexpr (TYPE==0) {
            const U16 *w = reinterpret_cast<const U16 *>(raw)+j;
            v0=unpack_bf(w); v1=unpack_bf(w+16);
            v2=unpack_bf(w+32); v3=unpack_bf(w+48);
        } else if constexpr (TYPE==3) {
            const float *w = reinterpret_cast<const float *>(raw)+j;
            v0=_mm512_loadu_ps(w); v1=_mm512_loadu_ps(w+16);
            v2=_mm512_loadu_ps(w+32); v3=_mm512_loadu_ps(w+48);
        } else if constexpr (TYPE==1) {
            const auto *w=reinterpret_cast<const __m128i *>(raw+j);
            v0=unpack_s8(_mm_loadu_si128(w)); v1=unpack_s8(_mm_loadu_si128(w+1));
            v2=unpack_s8(_mm_loadu_si128(w+2)); v3=unpack_s8(_mm_loadu_si128(w+3));
        } else {
            // Each packed byte is 0xHL. Expand to 16 bits 0x0H0L before
            // subtracting the bias from each byte, preserving input order.
            const auto *block=raw+(j/64)*(8*bits_per<TYPE>);
            auto packed=_mm256_loadu_si256(reinterpret_cast<const __m256i *>(block));
            auto u=_mm512_cvtepu8_epi16(packed);
            auto hl=_mm512_and_si512(_mm512_or_si512(u,_mm512_slli_epi16(u,4)),_mm512_set1_epi16(0x0f0f));
            __m512i q;
            if constexpr (TYPE==2) {
                q=_mm512_sub_epi8(hl,_mm512_set1_epi8(8));
            } else {
                // INT5/INT6/INT7: bit planes follow the 32 low-nibble bytes.
                // LSB in each mask corresponds to the first element (x86).
                // A zero in the highest plane subtracts the midpoint.
                std::uint64_t msb;
                std::memcpy(&msb,block+8*(bits_per<TYPE>-1),8);
                if constexpr (TYPE==4 || TYPE==6) {
                    std::uint64_t p4;
                    std::memcpy(&p4,block+32,8);
                    hl=_mm512_mask_add_epi8(hl,p4,hl,_mm512_set1_epi8(16));
                }
                if constexpr (TYPE==6) {
                    std::uint64_t p5;
                    std::memcpy(&p5,block+40,8);
                    hl=_mm512_mask_add_epi8(hl,p5,hl,_mm512_set1_epi8(32));
                }
                constexpr int bias=1<<(bits_per<TYPE>-1);
                q=_mm512_mask_sub_epi8(hl,~msb,hl,_mm512_set1_epi8(bias));
            }
            v0=unpack_s8(_mm512_castsi512_si128(q));
            v1=unpack_s8(_mm512_extracti32x4_epi32(q,1));
            v2=unpack_s8(_mm512_extracti32x4_epi32(q,2));
            v3=unpack_s8(_mm512_extracti32x4_epi32(q,3));
        }
        if constexpr (quantized<TYPE>) {
            __m512 factor = _mm512_set1_ps(_cvtsh_ss(sc[j/64]));
            __m512 lo=_mm512_mul_ps(v0,_mm512_loadu_ps(x+j));
            __m512 hi=_mm512_mul_ps(v2,_mm512_loadu_ps(x+j+32));
            lo=_mm512_fmadd_ps(v1,_mm512_loadu_ps(x+j+16),lo);
            hi=_mm512_fmadd_ps(v3,_mm512_loadu_ps(x+j+48),hi);
            sum=_mm512_fmadd_ps(_mm512_add_ps(lo,hi),factor,sum);
        } else {
            sum=_mm512_fmadd_ps(v0,_mm512_loadu_ps(x+j),sum);
            a=_mm512_fmadd_ps(v1,_mm512_loadu_ps(x+j+16),a);
            b=_mm512_fmadd_ps(v2,_mm512_loadu_ps(x+j+32),b);
            c=_mm512_fmadd_ps(v3,_mm512_loadu_ps(x+j+48),c);
        }
    }
    if constexpr (TYPE==0 || TYPE==3) sum=_mm512_add_ps(_mm512_add_ps(sum,a),_mm512_add_ps(b,c));
    return _mm512_reduce_add_ps(sum);
}
#else
inline float half_to_float(U16 h) {
    const int e=(h>>10)&31, f=h&1023;
    float x=e==31 ? (f ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity())
                  : e ? std::ldexp(float(1024+f),e-25) : std::ldexp(float(f),-24);
    return h&0x8000 ? -x:x;
}
template<int TYPE>
inline float dot(int n,const U8 *raw,const U16 *sc,const float *x) {
    float sum=0;
    for(int j=0;j<n;j+=64) {
        float group=0;
        for(int k=j;k<j+64;++k) {
            float v;
            if constexpr (TYPE==0) {
                std::uint32_t bits=std::uint32_t(reinterpret_cast<const U16 *>(raw)[k])<<16;
                std::memcpy(&v,&bits,sizeof(v));
            } else if constexpr (TYPE==3) v=reinterpret_cast<const float *>(raw)[k];
            else if constexpr (TYPE==1) v=float(reinterpret_cast<const std::int8_t *>(raw)[k]);
            else {
                constexpr int bits=bits_per<TYPE>;
                const U8 *block=raw+(j/64)*(8*bits);
                const int idx=k-j;
                int q=(block[idx/2]>>((idx%2)*4))&15;
                for(int p=4;p<bits;++p)
                    q|=((block[8*p+idx/8]>>(idx%8))&1)<<p;
                v=float(q-(1<<(bits-1)));
            }
            group+=v*x[k];
        }
        if constexpr (quantized<TYPE>) group*=half_to_float(sc[j/64]);
        sum+=group;
    }
    return sum;
}
#endif

template<int TYPE>
void run(int m,int n,const void *weight,const void *scales,const float *x,float *y,int threads) {
    constexpr std::size_t bits=bits_per<TYPE>;
    const auto stride=std::size_t(n)*bits/8;
    const auto *w=static_cast<const U8 *>(weight);
    const auto *s=static_cast<const U16 *>(scales);
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(threads>1 && m>=threads) num_threads(threads)
    #endif
    for(int i=0;i<m;i++){
        const U16 *sc=nullptr;
        if constexpr (quantized<TYPE>) sc=s+std::size_t(i)*(n/64);
        y[i]=dot<TYPE>(n,w+std::size_t(i)*stride,sc,x);
    }
}
}
extern "C" void linear(int type,int m,int n,const void *weight,const void *scales,
                       const float *x,float *y,int threads) {
    if(m<1 || n<1 || n%64 || !weight || !x || !y || ((type!=0 && type!=3) && !scales)) return;
    if(threads<1) threads=1;
    switch(type){
        case 0:run<0>(m,n,weight,scales,x,y,threads);break;
        case 1:run<1>(m,n,weight,scales,x,y,threads);break;
        case 2:run<2>(m,n,weight,scales,x,y,threads);break;
        case 3:run<3>(m,n,weight,scales,x,y,threads);break;
        case 4:run<4>(m,n,weight,scales,x,y,threads);break;
        case 5:run<5>(m,n,weight,scales,x,y,threads);break;
        case 6:run<6>(m,n,weight,scales,x,y,threads);break;
    }
}

// INT5 with compact indices. Each block contains 64 values in 40 bytes:
// 32 low-nibble pairs and 8 bytes of the high bit plane, little-endian.
// One FP32 table of 256 (possibly signed) scales is shared by the matrix.
namespace {
#ifdef LINEAR_AVX512
inline __m512i unpack5(const U8 *block) {
    auto u=_mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(block)));
    auto low=_mm512_and_si512(_mm512_or_si512(u,_mm512_slli_epi16(u,4)),_mm512_set1_epi16(0x0f0f));
    std::uint64_t high;
    std::memcpy(&high,block+32,8);
    return _mm512_mask_sub_epi8(low,~high,low,_mm512_set1_epi8(16));
}
#endif

template<bool DENSE>
inline void table5row(int n,const U8 *__restrict__ w,const U8 *__restrict__ indices,
                      const float *__restrict__ lut,const float *__restrict__ x,
                      float *__restrict__ out) {
#ifdef LINEAR_AVX512
    __m512 sum=_mm512_setzero_ps();
#else
    float sum=0;
#endif
    for(int j=0;j<n;j+=64,w+=40) {
        const float f=lut[*indices++];
#ifdef LINEAR_AVX512
        const __m512 gain=_mm512_set1_ps(f);
        const __m512i q=unpack5(w);
        const __m512 v0=unpack_s8(_mm512_castsi512_si128(q));
        const __m512 v1=unpack_s8(_mm512_extracti32x4_epi32(q,1));
        const __m512 v2=unpack_s8(_mm512_extracti32x4_epi32(q,2));
        const __m512 v3=unpack_s8(_mm512_extracti32x4_epi32(q,3));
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
            const int low=(w[p/2]>>((p%2)*4))&15;
            const int high=(w[32+p/8]>>(p%8))&1;
            const float q=float(low+16*high-16);
            if constexpr (DENSE) out[j+p]=q*f;
            else partial+=q*x[j+p];
        }
        if constexpr (!DENSE) sum+=partial*f;
#endif
    }
    if constexpr (!DENSE) {
#ifdef LINEAR_AVX512
        out[0]=_mm512_reduce_add_ps(sum);
#else
        out[0]=sum;
#endif
    }
}

template<bool DENSE>
void run5table(int m,int n,const U8 *w,const U8 *indices,const float *lut,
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
        table5row<DENSE>(n,w+40*start,indices+start,lut,x,out+i*outstride);
    }
}
}
extern "C" void linear5table(int m,int n,const std::uint8_t *weight,const std::uint8_t *indices,
                             const float *lut,const float *x,float *y,int threads) {
    run5table<false>(m,n,weight,indices,lut,x,y,threads);
}
extern "C" void dense5table(int m,int n,const std::uint8_t *weight,const std::uint8_t *indices,
                            const float *lut,float *out,int threads) {
    run5table<true>(m,n,weight,indices,lut,nullptr,out,threads);
}
