// Origami v6. Ricerca delle scale e compensazione dell'errore derivate da v5.
// La larghezza del codice può cambiare dopo ogni gruppo di 64 coefficienti.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#if defined(__AVX512F__) && !defined(LINEAR_PORTABLE)
#include <immintrin.h>
#define ENC6_VEC
#endif

namespace {
using U8 = std::uint8_t;
using U32 = std::uint32_t;
using Sz = std::size_t;
constexpr int bits[] = {3, 4, 6, 8};
constexpr int below[] = {12, 6, 3, 2};
constexpr int above[] = {5, 4, 4, 3};

inline float nearest(float x, float cap) {
    return std::max(-cap, std::min(cap - 1.f, std::nearbyint(x)));
}

inline int choose(const float *w, const float *d, const float *lut,
                  const float *inv, int tag, float cap) {
    float peak = 0.f;
    #pragma omp simd reduction(max:peak)
    for (int k = 0; k < 64; ++k)
        peak = std::max(peak, std::abs(w[k]));
    int center = std::min(127, int(std::lower_bound(lut, lut + 128, peak / cap) - lut));
    int first = std::max(0, center - below[tag]);
    int last = std::min(127, center + above[tag]);
    int which = first;
    float best = std::numeric_limits<float>::max();
    // Cambiare segno alla scala cambia il lato con un livello in più.
    for (int sign : {0, 128}) {
        for (int i = sign + first; i <= sign + last; ++i) {
#ifdef ENC6_VEC
            __m512 s = _mm512_set1_ps(lut[i]), r = _mm512_set1_ps(inv[i]);
            __m512 sum = _mm512_setzero_ps();
            for (int k = 0; k < 64; k += 16) {
                __m512 x = _mm512_loadu_ps(w + k);
                __m512 q = _mm512_roundscale_ps(_mm512_mul_ps(x, r),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                q = _mm512_max_ps(_mm512_set1_ps(-cap),
                                  _mm512_min_ps(_mm512_set1_ps(cap - 1), q));
                __m512 e = _mm512_fmsub_ps(q, s, x);
                sum = _mm512_fmadd_ps(_mm512_mul_ps(e, e), _mm512_loadu_ps(d + k), sum);
            }
            float loss = _mm512_reduce_add_ps(sum);
#else
            float loss = 0.f;
            #pragma omp simd reduction(+:loss)
            for (int k = 0; k < 64; ++k) {
                float e = nearest(w[k] * inv[i], cap) * lut[i] - w[k];
                loss += d[k] * (e * e);
            }
#endif
            if (loss < best) {
                best = loss;
                which = i;
            }
        }
    }
    return which;
}

// Ogni piano conserva l'ordine naturale delle colonne all'interno di un vettore.
inline void pack(const float *codes, int tag, U8 *out) {
    const int cap = 1 << (bits[tag] - 1);
    U8 c[64];
    #pragma omp simd
    for (int i = 0; i < 64; ++i)
        c[i] = U8(int(codes[i]) + cap);
    if (tag == 3) {
        std::memcpy(out, c, 64);
        return;
    }
    if (tag >= 1) {
        #pragma omp simd
        for (int i = 0; i < 32; ++i)
            out[i] = U8((c[i] & 15) | (c[i + 32] << 4));
    }
    if (tag == 2 || tag == 0) {
        const int shift = tag == 0 ? 0 : 4;
        U8 *p = out + (tag == 0 ? 0 : 32);
        #pragma omp simd
        for (int i = 0; i < 16; ++i) {
            p[i] = U8(((c[i] >> shift) & 3)
                | (((c[i + 16] >> shift) & 3) << 2)
                | (((c[i + 32] >> shift) & 3) << 4)
                | (((c[i + 48] >> shift) & 3) << 6));
        }
    }
    if (tag == 0) {
        for (int i = 0; i < 8; ++i) {
            unsigned mask = 0;
            for (int j = 0; j < 8; ++j)
                mask |= (c[8*i + j] >> 2) << j;
            out[16 + i] = U8(mask);
        }
    }
}

// Le righe di una tessera condividono la stessa U, con bit e scale indipendenti.
template<int T>
inline void tile(const float *w, int n, const float *diag, const float *lut,
                 const float *inverse, const float *u, const U8 *labels,
                 U8 **cursor, U8 *scales) {
    alignas(64) float buf[T][64], codes[T][64];
    float scale[T], recip[T], cap[T];
    for (int t = 0; t < T; ++t) {
        const float *a = w + Sz(t) * n;
        int tag = labels[Sz(t) * (n/64)];
        cap[t] = float(1 << (bits[tag] - 1));
        const int base = 256 * tag;
        int idx = choose(a, diag, lut + base, inverse + base, tag, cap[t]);
        scales[Sz(t) * (n/64)] = U8(idx);
        scale[t] = lut[base + idx];
        recip[t] = inverse[base + idx];
        if (u) {
            std::memcpy(buf[t], a, 64 * sizeof(float));
        } else {
            #pragma omp simd
            for (int k = 0; k < 64; ++k)
                codes[t][k] = nearest(a[k] * recip[t], cap[t]);
        }
    }
    if (u) {
        for (int k = 0; k < 64; ++k) {
            const float *r = u + k * 64;
            for (int t = 0; t < T; ++t) {
                float val = buf[t][k];
                float code = nearest(val * recip[t], cap[t]);
                codes[t][k] = code;
                float error = val - code * scale[t];
#ifdef ENC6_VEC
                // Le colonne già risolte non vengono più lette da buf.
                const __m512 err = _mm512_set1_ps(error);
                for (int j = k & ~15; j < 64; j += 16) {
                    auto z = _mm512_load_ps(buf[t] + j);
                    _mm512_store_ps(buf[t] + j, _mm512_fnmadd_ps(err, _mm512_loadu_ps(r+j), z));
                }
#else
                #pragma omp simd
                for (int j = k + 1; j < 64; ++j)
                    buf[t][j] -= error * r[j];
#endif
            }
        }
    }
    for (int t = 0; t < T; ++t) {
        int tag = labels[Sz(t) * (n/64)];
        pack(codes[t], tag, cursor[t]);
        cursor[t] += 8 * bits[tag];
    }
}
} // namespace

extern "C" int encode6(int m, int n, const float *w, const float *lut,
                       const float *diag, const float *U, const U8 *labels,
                       const U32 *offsets, U8 *q, U8 *scales, int threads) {
    if (m < 1 || n < 1 || n % 256 || !w || !lut || !diag || !labels ||
        !offsets || !q || !scales || offsets[0] != 0 || threads < 1)
        return -1;
    float inverse[1024];
    for (int j = 0; j < 1024; ++j) {
        if (!std::isfinite(lut[j]) || std::abs(lut[j]) < std::numeric_limits<float>::min())
            return -2;
        inverse[j] = 1.f / lut[j];
    }
    const Sz groups = n / 64;
    int bad = 0;
    #pragma omp parallel for schedule(static) num_threads(threads) if(threads>1) reduction(+:bad)
    for (Sz begin = 0; begin < Sz(m); begin += 16) {
        const int rows = int(std::min(Sz(m) - begin, Sz(16)));
        U8 *cursor[16];
        bool ok = true;
        for (int i = 0; i < rows; ++i) {
            Sz row = begin + i;
            Sz end = offsets[row];
            for (Sz j = 0; j < groups; ++j) {
                int tag = labels[row * groups + j];
                if (tag > 3) { ok = false; break; }
                end += 8 * bits[tag];
            }
            if (end != offsets[row+1] || end > offsets[m]) ok = false;
            if (!ok) break;
            cursor[i] = q + offsets[row];
        }
        if (!ok) { ++bad; continue; }
        for (Sz j = 0; j < groups; ++j) {
            int i = 0;
            for (; i + 4 <= rows; i += 4) {
                const Sz block = (begin + i) * groups + j;
                tile<4>(w + 64*block, n, diag + 64*j, lut, inverse,
                        U ? U + 4096*j : nullptr, labels + block, cursor+i, scales + block);
            }
            for (; i < rows; ++i) {
                const Sz block = (begin + i) * groups + j;
                tile<1>(w + 64*block, n, diag + 64*j, lut, inverse,
                        U ? U + 4096*j : nullptr, labels + block, cursor+i, scales + block);
            }
        }
    }
    return bad ? -3 : 0;
}
