// Loss per group of 64 in the physical column order of v5 D.
// Levels of the ranking are the high 16 bits of non-negative binary32 scores.
#include <cstdint>
#include <cstring>
#include <cmath>

extern "C" int importance(int m, int n, const uint16_t *reference, const float *approx,
                          const int *columns, const float *x, const float *g,
                          uint16_t *labels, int nt) {
    if (m <= 0 || n <= 0 || n%64 || nt <= 0) return 1;
    int bad = 0;
    #pragma omp parallel for reduction(+:bad) schedule(static) num_threads(nt)
    for (int i=0; i<m; ++i) {
        const auto row = int64_t(i)*n;
        for (int j=0; j<n; j+=64) {
            alignas(64) float term[64];
            #pragma omp simd
            for (int k=0; k<64; ++k) {
                uint32_t bits = uint32_t(reference[row+columns[j+k]]) << 16;
                float exact;
                std::memcpy(&exact, &bits, sizeof(exact));
                float e = exact-approx[row+j+k];
                term[k] = e*e*x[j+k]*g[i];
            }
            float sum = 0;
            for (float v : term) sum += v;
            if (!(sum >= 0) || !std::isfinite(sum)) ++bad;
            uint32_t code;
            std::memcpy(&code, &sum, sizeof(sum));
            labels[(row+j)/64] = code >> 16;
        }
    }
    return bad ? 2 : 0;
}
