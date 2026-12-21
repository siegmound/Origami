// Origami v4. A ogni blocco di 64 pesi corrisponde una scala con segno.
// U, se presente, contiene un triangolo superiore normalizzato per blocco.
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <cstddef>
#include <type_traits>
#if defined(__AVX512F__) && !defined(LINEAR_PORTABLE)
#include <immintrin.h>
#define ENC4_VEC
#endif
namespace {
using U8=std::uint8_t;
using Sz=std::size_t;
template<int B> inline float nearest(float x){
    constexpr float cap=float(1<<(B-1));
    return std::max(-cap,std::min(cap-1.f,std::nearbyint(x)));
}
template<int B>
inline int choose(const float *w,const float *d,const float *lut,const float *inv){
    constexpr int cap=1<<(B-1);
    float peak=0.f;
    #pragma omp simd reduction(max:peak)
    for(int k=0;k<64;++k)peak=std::max(peak,std::abs(w[k]));
    int center=std::min(127,int(std::lower_bound(lut,lut+128,peak/cap)-lut));
    int first=std::max(0,center-6),last=std::min(127,center+4);
    int which=0;
    float best=std::numeric_limits<float>::max();
    for(int sign: {0,128}){
        for(int i=sign+first;i<=sign+last;++i){
#ifdef ENC4_VEC
            __m512 s=_mm512_set1_ps(lut[i]),r=_mm512_set1_ps(inv[i]);
            __m512 sum=_mm512_setzero_ps();
            for(int k=0;k<64;k+=16){
                __m512 x=_mm512_loadu_ps(w+k);
                __m512 q=_mm512_roundscale_ps(_mm512_mul_ps(x,r),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
                q=_mm512_max_ps(_mm512_set1_ps(-cap),_mm512_min_ps(_mm512_set1_ps(cap-1),q));
                __m512 e=_mm512_fmsub_ps(q,s,x);
                sum=_mm512_fmadd_ps(_mm512_mul_ps(e,e),_mm512_loadu_ps(d+k),sum);
            }
            float loss=_mm512_reduce_add_ps(sum);
#else
            float loss=0.f;
            #pragma omp simd reduction(+:loss)
            for(int k=0;k<64;++k){
                float e=nearest<B>(w[k]*inv[i])*lut[i]-w[k];
                loss+=d[k]*(e*e);
            }
#endif
            if(loss<best){best=loss;which=i;}
        }
    }
    return which;
}
template<int B>
inline void pack(const float *codes,U8 *out){
    constexpr int cap=1<<(B-1);
    #pragma omp simd
    for(int j=0;j<32;++j){
        int a=int(codes[j*2])+cap,b=int(codes[j*2+1])+cap;
        out[j]=U8((a&15)|((b&15)<<4));
    }
    if constexpr(B==5){
        for(int i=0;i<8;++i){
            unsigned mask=0;
            for(int k=0;k<8;++k)mask|=(codes[i*8+k]>=0.f)<<k;
            out[32+i]=U8(mask);
        }
    }
}
template<int B,int T>
inline void tile(const float *w,int n,const float *d,const float *lut,const float *inv,
                 const float *u,U8 *q,U8 *s){
    alignas(64) float buf[T][64],codes[T][64];
    float scale[T],recip[T];
    for(int t=0;t<T;++t){
        const float *a=w+Sz(t)*n;
        int idx=choose<B>(a,d,lut,inv);
        s[Sz(t)*(n/64)]=U8(idx);
        scale[t]=lut[idx];recip[t]=inv[idx];
        if(u)std::memcpy(buf[t],a,64*sizeof(float));
        else {
            #pragma omp simd
            for(int k=0;k<64;++k)codes[t][k]=nearest<B>(a[k]*recip[t]);
        }
    }
    if(u){
        for(int k=0;k<64;++k){
            const auto *r=u+k*64;
            for(int t=0;t<T;++t){
                const float val=buf[t][k];
                const float code=nearest<B>(val*recip[t]);
                codes[t][k]=code;
                const float error=val-code*scale[t];
#ifdef ENC4_VEC
                // Le posizioni già decise in buf non vengono più lette.
                const __m512 err=_mm512_set1_ps(error);
                for(int l=k&~15;l<64;l+=16){
                    auto z=_mm512_load_ps(buf[t]+l);
                    _mm512_store_ps(buf[t]+l,_mm512_fnmadd_ps(err,_mm512_loadu_ps(r+l),z));
                }
#else
                #pragma omp simd
                for(int l=k+1;l<64;++l)buf[t][l]-=error*r[l];
#endif
            }
        }
    }
    for(int t=0;t<T;++t)pack<B>(codes[t],q+Sz(t)*(n/8)*B);
}
template<int B> void run(int m,int n,const float *w,const float *lut,const float *diag,
                          const float *U,U8 *q,U8 *s,int threads){
    float inv[256];
    for(int j=0;j<256;++j)inv[j]=1.f/lut[j];
    const int blocks=n/64;
    // Riutilizza il triangolo tra righe adiacenti.
    #pragma omp parallel for schedule(static) num_threads(threads) if(threads>1)
    for(int begin=0;begin<m;begin+=16){
        const int end=std::min(begin+16,m);
        for(int j=0;j<blocks;++j){
            int i=begin;
            auto call=[&](auto count){
                constexpr int T=decltype(count)::value;
                const Sz block=Sz(i)*blocks+j;
                tile<B,T>(w+64*block,n,diag+64*j,lut,inv,U?U+Sz(j)*4096:nullptr,
                          q+block*(8*B),s+block);
            };
            for(;i+4<=end;i+=4)call(std::integral_constant<int,4>{});
            for(;i<end;++i)call(std::integral_constant<int,1>{});
        }
    }
}
}
extern "C" int encode(int m,int n,int bits, const float *w,const float *lut,const float *diag,
                      const float *U,std::uint8_t *q,std::uint8_t *s,int threads){
    if(m<1||n<1||n%64||(bits!=4&&bits!=5)||!w||!lut||!diag||!q||!s)return -1;
    for(int i=0;i<256;++i)if(!std::isfinite(lut[i])||lut[i]==0.f)return -2;
    threads=std::max(threads,1);
    if(bits==4)run<4>(m,n,w,lut,diag,U,q,s,threads);
    else run<5>(m,n,w,lut,diag,U,q,s,threads);
    return 0;
}
