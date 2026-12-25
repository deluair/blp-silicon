/*
 * Equally-vectorized NEON-intrinsics C baseline (`<arm_neon.h>`) for BLP (1995).
 *
 * Implements the EXACT SAME micro-architecture as `dist/blp_arm64`:
 *   - 2-wide / 4-wide NEON FP64 inline Cody-Waite + degree-12 Horner `exp`
 *     (NaN-preserving, underflows x < -708 cleanly to 0.0)
 *   - 4-row register-blocked NEON `vfmaq_f64` for both `D += A^T x` and `phi = A r`
 *   - Full overflow-checked input bounds validation, NaN-safe convergence checks,
 *     and explicit `converged` / `unconverged_markets` status
 *
 * Compiled with:
 *   clang -O3 -mcpu=native -Wall -Wextra -Werror -lm -o baselines/c/blp_c_simd baselines/c/blp_c_simd.c
 */

#include <arm_neon.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define BLP_MAGIC 0x0035393931504C42ULL

static inline uint64_t read_cntvct(void) {
    uint64_t val;
    __asm__ volatile("isb\nmrs %0, cntvct_el0" : "=r"(val));
    return val;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t val;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(val));
    return val;
}

static inline size_t align64(size_t off) {
    return (off + 63ULL) & ~63ULL;
}

static int checked_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    return __builtin_mul_overflow(a, b, out) ? -1 : 0;
}

static int advance_section(
    size_t *off,
    uint64_t nbytes,
    size_t fsize,
    int align_after
) {
    uint64_t next = 0;
    if (__builtin_add_overflow((uint64_t)(*off), nbytes, &next)) return -1;
    if (next > (uint64_t)fsize) return -1;
    if (align_after) {
        uint64_t pad = 0;
        if (__builtin_add_overflow(next, 15ULL, &pad)) return -1;
        next = pad & ~15ULL;
        if (next > (uint64_t)fsize) return -1;
    }
    *off = (size_t)next;
    return 0;
}

typedef struct {
    uint64_t magic;
    uint64_t T;
    uint64_t N;
    uint64_t I;
    uint64_t K;
    uint64_t M;
    uint64_t S;
    uint64_t max_iters;
    double tol;
    uint64_t reserved;
} BlpHeader;

/* Inline 2-wide NEON FP64 Cody-Waite + degree-12 Horner exp (matches dist/blp_arm64) */
static inline __attribute__((always_inline)) float64x2_t neon_exp_f64x2(float64x2_t x) {
    const float64x2_t lo = vdupq_n_f64(-708.0);
    const float64x2_t hi = vdupq_n_f64(709.0);
    const float64x2_t inv_ln2 = vdupq_n_f64(1.44269504088896340736);
    const float64x2_t ln2_hi = vdupq_n_f64(0x1.62e42fee00000p-1);
    const float64x2_t ln2_lo = vdupq_n_f64(1.90821492927058770002e-10);
    const float64x2_t one = vdupq_n_f64(1.0);
    const int64x2_t bias = vdupq_n_s64(1023);

    uint64x2_t underflow_mask = vcgtq_f64(lo, x); /* true iff x < -708.0, false for NaN */
    x = vmaxq_f64(x, lo);
    x = vminq_f64(x, hi);

    float64x2_t kf = vrndnq_f64(vmulq_f64(x, inv_ln2));
    int64x2_t ki = vcvtnq_s64_f64(kf);
    float64x2_t r = vfmsq_f64(x, kf, ln2_hi);
    r = vfmsq_f64(r, kf, ln2_lo);

    float64x2_t p = vdupq_n_f64(1.0 / 479001600.0);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 39916800.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 362880.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 5040.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 720.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 120.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 6.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(0.5), p, r);
    p = vfmaq_f64(one, p, r);
    p = vfmaq_f64(one, p, r);

    int64x2_t scale_bits = vshlq_n_s64(vaddq_s64(ki, bias), 52);
    float64x2_t res = vmulq_f64(p, vreinterpretq_f64_s64(scale_bits));
    return vreinterpretq_f64_u64(vbicq_u64(vreinterpretq_u64_f64(res), underflow_mask));
}

static double blp_contract_step_simd(
    uint64_t J,
    uint64_t I,
    const double *restrict delta,
    const double *restrict A,
    const double *restrict b,
    const double *restrict w,
    const double *restrict log_s,
    double *restrict x,
    double *restrict D,
    double *restrict delta_next,
    double *restrict shares_out
) {
    double d_shift = 0.0;
    for (uint64_t j = 0; j < J; j++) {
        if (isnan(delta[j]) || delta[j] > d_shift) d_shift = delta[j];
    }

    float64x2_t v_dshift = vdupq_n_f64(d_shift);
    float64x2_t v_sshift = neon_exp_f64x2(vdupq_n_f64(-d_shift));
    uint64_t j = 0;
    for (; j + 2 <= J; j += 2) {
        float64x2_t dj = vld1q_f64(delta + j);
        vst1q_f64(x + j, neon_exp_f64x2(vsubq_f64(dj, v_dshift)));
    }
    if (j < J) {
        float64x2_t dj = vdupq_n_f64(delta[j]);
        x[j] = vgetq_lane_f64(neon_exp_f64x2(vsubq_f64(dj, v_dshift)), 0);
    }

    /* Phase C1: D = b * s_shift */
    for (uint64_t i = 0; i < I; i += 8) {
        vst1q_f64(D + i + 0, vmulq_f64(vld1q_f64(b + i + 0), v_sshift));
        vst1q_f64(D + i + 2, vmulq_f64(vld1q_f64(b + i + 2), v_sshift));
        vst1q_f64(D + i + 4, vmulq_f64(vld1q_f64(b + i + 4), v_sshift));
        vst1q_f64(D + i + 6, vmulq_f64(vld1q_f64(b + i + 6), v_sshift));
    }

    /* Phase C2: 4-row register-blocked D += A^T x */
    j = 0;
    for (; j + 4 <= J; j += 4) {
        float64x2_t x0 = vdupq_n_f64(x[j + 0]);
        float64x2_t x1 = vdupq_n_f64(x[j + 1]);
        float64x2_t x2 = vdupq_n_f64(x[j + 2]);
        float64x2_t x3 = vdupq_n_f64(x[j + 3]);
        const double *A0 = A + (j + 0) * I;
        const double *A1 = A + (j + 1) * I;
        const double *A2 = A + (j + 2) * I;
        const double *A3 = A + (j + 3) * I;
        for (uint64_t i = 0; i < I; i += 8) {
            float64x2_t d0 = vld1q_f64(D + i + 0);
            float64x2_t d1 = vld1q_f64(D + i + 2);
            float64x2_t d2 = vld1q_f64(D + i + 4);
            float64x2_t d3 = vld1q_f64(D + i + 6);

            d0 = vfmaq_f64(d0, vld1q_f64(A0 + i + 0), x0);
            d1 = vfmaq_f64(d1, vld1q_f64(A0 + i + 2), x0);
            d2 = vfmaq_f64(d2, vld1q_f64(A0 + i + 4), x0);
            d3 = vfmaq_f64(d3, vld1q_f64(A0 + i + 6), x0);

            d0 = vfmaq_f64(d0, vld1q_f64(A1 + i + 0), x1);
            d1 = vfmaq_f64(d1, vld1q_f64(A1 + i + 2), x1);
            d2 = vfmaq_f64(d2, vld1q_f64(A1 + i + 4), x1);
            d3 = vfmaq_f64(d3, vld1q_f64(A1 + i + 6), x1);

            d0 = vfmaq_f64(d0, vld1q_f64(A2 + i + 0), x2);
            d1 = vfmaq_f64(d1, vld1q_f64(A2 + i + 2), x2);
            d2 = vfmaq_f64(d2, vld1q_f64(A2 + i + 4), x2);
            d3 = vfmaq_f64(d3, vld1q_f64(A2 + i + 6), x2);

            d0 = vfmaq_f64(d0, vld1q_f64(A3 + i + 0), x3);
            d1 = vfmaq_f64(d1, vld1q_f64(A3 + i + 2), x3);
            d2 = vfmaq_f64(d2, vld1q_f64(A3 + i + 4), x3);
            d3 = vfmaq_f64(d3, vld1q_f64(A3 + i + 6), x3);

            vst1q_f64(D + i + 0, d0);
            vst1q_f64(D + i + 2, d1);
            vst1q_f64(D + i + 4, d2);
            vst1q_f64(D + i + 6, d3);
        }
    }
    for (; j < J; j++) {
        float64x2_t x0 = vdupq_n_f64(x[j]);
        const double *A0 = A + j * I;
        for (uint64_t i = 0; i < I; i += 8) {
            vst1q_f64(D + i + 0, vfmaq_f64(vld1q_f64(D + i + 0), vld1q_f64(A0 + i + 0), x0));
            vst1q_f64(D + i + 2, vfmaq_f64(vld1q_f64(D + i + 2), vld1q_f64(A0 + i + 2), x0));
            vst1q_f64(D + i + 4, vfmaq_f64(vld1q_f64(D + i + 4), vld1q_f64(A0 + i + 4), x0));
            vst1q_f64(D + i + 6, vfmaq_f64(vld1q_f64(D + i + 6), vld1q_f64(A0 + i + 6), x0));
        }
    }

    /* Phase D: D = w / D */
    for (uint64_t i = 0; i < I; i += 8) {
        vst1q_f64(D + i + 0, vdivq_f64(vld1q_f64(w + i + 0), vld1q_f64(D + i + 0)));
        vst1q_f64(D + i + 2, vdivq_f64(vld1q_f64(w + i + 2), vld1q_f64(D + i + 2)));
        vst1q_f64(D + i + 4, vdivq_f64(vld1q_f64(w + i + 4), vld1q_f64(D + i + 4)));
        vst1q_f64(D + i + 6, vdivq_f64(vld1q_f64(w + i + 6), vld1q_f64(D + i + 6)));
    }

    /* Phase E: 4-row register-blocked phi = A r + log update */
    double max_diff = 0.0;
    j = 0;
    for (; j + 4 <= J; j += 4) {
        float64x2_t a00 = vdupq_n_f64(0.0), a01 = vdupq_n_f64(0.0);
        float64x2_t a10 = vdupq_n_f64(0.0), a11 = vdupq_n_f64(0.0);
        float64x2_t a20 = vdupq_n_f64(0.0), a21 = vdupq_n_f64(0.0);
        float64x2_t a30 = vdupq_n_f64(0.0), a31 = vdupq_n_f64(0.0);
        const double *A0 = A + (j + 0) * I;
        const double *A1 = A + (j + 1) * I;
        const double *A2 = A + (j + 2) * I;
        const double *A3 = A + (j + 3) * I;
        for (uint64_t i = 0; i < I; i += 4) {
            float64x2_t r0 = vld1q_f64(D + i + 0);
            float64x2_t r1 = vld1q_f64(D + i + 2);
            a00 = vfmaq_f64(a00, vld1q_f64(A0 + i + 0), r0);
            a01 = vfmaq_f64(a01, vld1q_f64(A0 + i + 2), r1);
            a10 = vfmaq_f64(a10, vld1q_f64(A1 + i + 0), r0);
            a11 = vfmaq_f64(a11, vld1q_f64(A1 + i + 2), r1);
            a20 = vfmaq_f64(a20, vld1q_f64(A2 + i + 0), r0);
            a21 = vfmaq_f64(a21, vld1q_f64(A2 + i + 2), r1);
            a30 = vfmaq_f64(a30, vld1q_f64(A3 + i + 0), r0);
            a31 = vfmaq_f64(a31, vld1q_f64(A3 + i + 2), r1);
        }
        double phis[4] = {
            vaddvq_f64(vaddq_f64(a00, a01)),
            vaddvq_f64(vaddq_f64(a10, a11)),
            vaddvq_f64(vaddq_f64(a20, a21)),
            vaddvq_f64(vaddq_f64(a30, a31)),
        };
        for (uint64_t k = 0; k < 4; k++) {
            uint64_t idx = j + k;
            double dn = log_s[idx] - log(phis[k]) + d_shift;
            delta_next[idx] = dn;
            if (shares_out) shares_out[idx] = x[idx] * phis[k];
            double diff = fabs(dn - delta[idx]);
            if (isnan(diff) || diff > max_diff) max_diff = diff;
        }
    }
    for (; j < J; j++) {
        float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
        float64x2_t s2 = vdupq_n_f64(0.0), s3 = vdupq_n_f64(0.0);
        const double *Aj = A + j * I;
        for (uint64_t i = 0; i < I; i += 8) {
            s0 = vfmaq_f64(s0, vld1q_f64(Aj + i + 0), vld1q_f64(D + i + 0));
            s1 = vfmaq_f64(s1, vld1q_f64(Aj + i + 2), vld1q_f64(D + i + 2));
            s2 = vfmaq_f64(s2, vld1q_f64(Aj + i + 4), vld1q_f64(D + i + 4));
            s3 = vfmaq_f64(s3, vld1q_f64(Aj + i + 6), vld1q_f64(D + i + 6));
        }
        double phi = vaddvq_f64(vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3)));
        double dn = log_s[j] - log(phi) + d_shift;
        delta_next[j] = dn;
        if (shares_out) shares_out[j] = x[j] * phi;
        double diff = fabs(dn - delta[j]);
        if (isnan(diff) || diff > max_diff) max_diff = diff;
    }
    return max_diff;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input.bin> <output.bin>\n", argv[0]);
        return 1;
    }

    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) {
        perror("open input");
        return 2;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(BlpHeader)) {
        close(fd);
        return 2;
    }
    size_t fsize = (size_t)st.st_size;
    const uint8_t *base = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) {
        perror("mmap");
        return 2;
    }

    const BlpHeader *hdr = (const BlpHeader *)base;
    if (hdr->magic != BLP_MAGIC) return 3;

    const uint64_t T = hdr->T;
    const uint64_t N = hdr->N;
    const uint64_t I = hdr->I;
    const uint64_t K = hdr->K;
    const uint64_t M = hdr->M;
    const uint64_t S = hdr->S;
    const uint64_t max_iters = hdr->max_iters;
    const double tol = hdr->tol;

    if (T < 1 || N < 1 || I < 8 || (I & 7ULL) != 0 || K < 1 || S < 1 || max_iters < 1 ||
        !isfinite(tol) || tol < 0.0) {
        return 3;
    }

    size_t off = 80;
    uint64_t t1 = 0, sz = 0, tmp = 0;

    if (__builtin_add_overflow(T, 1ULL, &t1) || checked_mul_u64(t1, 8ULL, &sz)) return 3;
    const uint64_t *market_offsets = (const uint64_t *)(base + off);
    if (advance_section(&off, sz, fsize, 1) != 0) return 3;

    if (checked_mul_u64(N, 8ULL, &sz)) return 3;
    const double *s_obs = (const double *)(base + off);
    if (advance_section(&off, sz, fsize, 1) != 0) return 3;
    const double *log_s_obs = (const double *)(base + off);
    if (advance_section(&off, sz, fsize, 1) != 0) return 3;
    const double *delta_init = (const double *)(base + off);
    if (advance_section(&off, sz, fsize, 1) != 0) return 3;

    if (checked_mul_u64(N, K, &tmp) || checked_mul_u64(tmp, 8ULL, &sz)) return 3;
    const double *X2 = (const double *)(base + off);
    if (advance_section(&off, sz, fsize, 1) != 0) return 3;

    if (checked_mul_u64(T, K, &tmp) || checked_mul_u64(tmp, I, &tmp) || checked_mul_u64(tmp, 8ULL, &sz)) return 3;
    const double *V = (const double *)(base + off);
    if (advance_section(&off, sz, fsize, 1) != 0) return 3;

    if (checked_mul_u64(T, I, &tmp) || checked_mul_u64(tmp, 8ULL, &sz)) return 3;
    const double *W_agents = (const double *)(base + off);
    if (advance_section(&off, sz, fsize, 1) != 0) return 3;

    if (checked_mul_u64(M, N, &tmp) || checked_mul_u64(tmp, 8ULL, &sz)) return 3;
    const double *M_iv = (const double *)(base + off);
    if (advance_section(&off, sz, fsize, 1) != 0) return 3;

    if (checked_mul_u64(M, M, &tmp) || checked_mul_u64(tmp, 8ULL, &sz)) return 3;
    const double *W_gmm = (const double *)(base + off);
    if (advance_section(&off, sz, fsize, 1) != 0) return 3;

    if (checked_mul_u64(S, K, &tmp) || checked_mul_u64(tmp, 8ULL, &sz)) return 3;
    const double *thetas = (const double *)(base + off);
    if (advance_section(&off, sz, fsize, 0) != 0) return 3;

    if (market_offsets[0] != 0) return 3;
    uint64_t J_max = 0;
    for (uint64_t t = 0; t < T; t++) {
        uint64_t a = market_offsets[t];
        uint64_t b = market_offsets[t + 1];
        if (b <= a || b > N) return 3;
        uint64_t J = b - a;
        if (J > J_max) J_max = J;
    }
    if (market_offsets[T] != N) return 3;

    uint64_t a_bytes = 0;
    if (checked_mul_u64(J_max, I, &tmp) || checked_mul_u64(tmp, sizeof(double), &a_bytes)) return 3;
    double *A = (double *)aligned_alloc(64, align64((size_t)a_bytes + 64));
    double *c_col = (double *)aligned_alloc(64, align64(I * sizeof(double) + 64));
    double *b_vec = (double *)aligned_alloc(64, align64(I * sizeof(double) + 64));
    double *D_vec = (double *)aligned_alloc(64, align64(I * sizeof(double) + 64));
    double *x_vec = (double *)aligned_alloc(64, align64((J_max + 4) * sizeof(double) + 64));
    double *d_cur = (double *)aligned_alloc(64, align64((J_max + 4) * sizeof(double) + 64));
    double *d1 = (double *)aligned_alloc(64, align64((J_max + 4) * sizeof(double) + 64));
    double *d2 = (double *)aligned_alloc(64, align64((J_max + 4) * sizeof(double) + 64));
    double *d_try = (double *)aligned_alloc(64, align64((J_max + 4) * sizeof(double) + 64));
    double *d_new = (double *)aligned_alloc(64, align64((J_max + 4) * sizeof(double) + 64));
    double *delta_all = (double *)aligned_alloc(64, align64((N + 4) * sizeof(double) + 64));
    double *g_vec = (double *)aligned_alloc(64, align64((M + 8) * sizeof(double)));
    if (!A || !c_col || !b_vec || !D_vec || !x_vec || !d_cur || !d1 || !d2 || !d_try || !d_new ||
        !delta_all || !g_vec) {
        return 6;
    }

    size_t out_bytes = (S + N + N) * sizeof(double) + S * sizeof(uint64_t);
    uint8_t *out_buf = (uint8_t *)calloc(1, out_bytes);
    if (!out_buf) return 6;
    double *Q_out = (double *)out_buf;
    double *delta_out = Q_out + S;
    double *shares_out = delta_out + N;
    uint64_t *iters_out = (uint64_t *)(shares_out + N);

    uint64_t t_start = read_cntvct();
    uint64_t total_evals = 0;
    uint64_t unconverged_markets = 0;

    for (uint64_t s = 0; s < S; s++) {
        const double *theta = thetas + s * K;
        uint64_t s_evals = 0;

        for (uint64_t t = 0; t < T; t++) {
            uint64_t a = market_offsets[t];
            uint64_t J = market_offsets[t + 1] - a;
            const double *X2_t = X2 + a * K;
            const double *V_t = V + t * K * I;
            const double *w_t = W_agents + t * I;
            const double *log_s_t = log_s_obs + a;

            /* 1. NEON mu[j, i] + c_col[i] + inline NEON exp for b and A */
            for (uint64_t i = 0; i < I; i += 8) {
                float64x2_t z = vdupq_n_f64(0.0);
                vst1q_f64(c_col + i + 0, z);
                vst1q_f64(c_col + i + 2, z);
                vst1q_f64(c_col + i + 4, z);
                vst1q_f64(c_col + i + 6, z);
            }
            for (uint64_t j = 0; j < J; j++) {
                double *Aj = A + j * I;
                const double *X2j = X2_t + j * K;
                float64x2_t c0 = vdupq_n_f64(theta[0] * X2j[0]);
                const double *V0 = V_t;
                for (uint64_t i = 0; i < I; i += 8) {
                    vst1q_f64(Aj + i + 0, vmulq_f64(vld1q_f64(V0 + i + 0), c0));
                    vst1q_f64(Aj + i + 2, vmulq_f64(vld1q_f64(V0 + i + 2), c0));
                    vst1q_f64(Aj + i + 4, vmulq_f64(vld1q_f64(V0 + i + 4), c0));
                    vst1q_f64(Aj + i + 6, vmulq_f64(vld1q_f64(V0 + i + 6), c0));
                }
                for (uint64_t k = 1; k < K; k++) {
                    double ck_s = theta[k] * X2j[k];
                    if (ck_s == 0.0) continue;
                    float64x2_t ck = vdupq_n_f64(ck_s);
                    const double *Vk = V_t + k * I;
                    for (uint64_t i = 0; i < I; i += 8) {
                        vst1q_f64(Aj + i + 0, vfmaq_f64(vld1q_f64(Aj + i + 0), vld1q_f64(Vk + i + 0), ck));
                        vst1q_f64(Aj + i + 2, vfmaq_f64(vld1q_f64(Aj + i + 2), vld1q_f64(Vk + i + 2), ck));
                        vst1q_f64(Aj + i + 4, vfmaq_f64(vld1q_f64(Aj + i + 4), vld1q_f64(Vk + i + 4), ck));
                        vst1q_f64(Aj + i + 6, vfmaq_f64(vld1q_f64(Aj + i + 6), vld1q_f64(Vk + i + 6), ck));
                    }
                }
                for (uint64_t i = 0; i < I; i += 8) {
                    vst1q_f64(c_col + i + 0, vmaxq_f64(vld1q_f64(c_col + i + 0), vld1q_f64(Aj + i + 0)));
                    vst1q_f64(c_col + i + 2, vmaxq_f64(vld1q_f64(c_col + i + 2), vld1q_f64(Aj + i + 2)));
                    vst1q_f64(c_col + i + 4, vmaxq_f64(vld1q_f64(c_col + i + 4), vld1q_f64(Aj + i + 4)));
                    vst1q_f64(c_col + i + 6, vmaxq_f64(vld1q_f64(c_col + i + 6), vld1q_f64(Aj + i + 6)));
                }
            }
            for (uint64_t i = 0; i < I; i += 4) {
                vst1q_f64(b_vec + i + 0, neon_exp_f64x2(vnegq_f64(vld1q_f64(c_col + i + 0))));
                vst1q_f64(b_vec + i + 2, neon_exp_f64x2(vnegq_f64(vld1q_f64(c_col + i + 2))));
            }
            for (uint64_t j = 0; j < J; j++) {
                double *Aj = A + j * I;
                for (uint64_t i = 0; i < I; i += 4) {
                    float64x2_t a0 = vsubq_f64(vld1q_f64(Aj + i + 0), vld1q_f64(c_col + i + 0));
                    float64x2_t a1 = vsubq_f64(vld1q_f64(Aj + i + 2), vld1q_f64(c_col + i + 2));
                    vst1q_f64(Aj + i + 0, neon_exp_f64x2(a0));
                    vst1q_f64(Aj + i + 2, neon_exp_f64x2(a1));
                }
            }

            /* 2. NaN-safe SQUAREM-3 contraction */
            memcpy(d_cur, delta_init + a, J * sizeof(double));
            uint64_t m_evals = 0;
            int converged = 0;

            for (uint64_t it = 0; it < max_iters; it++) {
                double diff1 = blp_contract_step_simd(J, I, d_cur, A, b_vec, w_t, log_s_t, x_vec, D_vec, d1, NULL);
                m_evals++;
                if (isfinite(diff1) && diff1 <= tol) {
                    memcpy(d_cur, d1, J * sizeof(double));
                    converged = 1;
                    break;
                }

                double diff2 = blp_contract_step_simd(J, I, d1, A, b_vec, w_t, log_s_t, x_vec, D_vec, d2, NULL);
                m_evals++;
                if (isfinite(diff2) && diff2 <= tol) {
                    memcpy(d_cur, d2, J * sizeof(double));
                    converged = 1;
                    break;
                }

                double rr = 0.0, vv = 0.0;
                for (uint64_t j = 0; j < J; j++) {
                    double rj = d1[j] - d_cur[j];
                    double vj = (d2[j] - d1[j]) - rj;
                    rr += rj * rj;
                    vv += vj * vj;
                }
                if (!isfinite(rr) || !isfinite(vv) || vv <= 1e-30) {
                    memcpy(d_cur, d2, J * sizeof(double));
                    continue;
                }

                double alpha = -sqrt(rr / vv);
                if (!isfinite(alpha)) {
                    memcpy(d_cur, d2, J * sizeof(double));
                    continue;
                }
                if (alpha > -1.0) alpha = -1.0;
                else if (alpha < -64.0) alpha = -64.0;

                double m2a = -2.0 * alpha;
                double a2 = alpha * alpha;
                for (uint64_t j = 0; j < J; j++) {
                    double rj = d1[j] - d_cur[j];
                    double vj = (d2[j] - d1[j]) - rj;
                    d_try[j] = d_cur[j] + m2a * rj + a2 * vj;
                }

                double diff_new = blp_contract_step_simd(J, I, d_try, A, b_vec, w_t, log_s_t, x_vec, D_vec, d_new, NULL);
                m_evals++;

                int ok = isfinite(diff_new);
                for (uint64_t j = 0; ok && j < J; j++) {
                    if (!isfinite(d_new[j]) || fabs(d_new[j]) >= 100.0) ok = 0;
                }
                if (ok) {
                    memcpy(d_cur, d_new, J * sizeof(double));
                    if (diff_new <= tol) {
                        converged = 1;
                        break;
                    }
                } else {
                    memcpy(d_cur, d2, J * sizeof(double));
                }
            }

            if (!converged) unconverged_markets++;

            memcpy(delta_all + a, d_cur, J * sizeof(double));
            if (s == 0) {
                memcpy(delta_out + a, d_cur, J * sizeof(double));
                blp_contract_step_simd(J, I, d_cur, A, b_vec, w_t, log_s_t, x_vec, D_vec, d1, shares_out + a);
            }
            s_evals += m_evals;
        }

        double Q = 0.0;
        if (M > 0) {
            for (uint64_t m = 0; m < M; m++) {
                const double *row = M_iv + m * N;
                float64x2_t acc0 = vdupq_n_f64(0.0), acc1 = vdupq_n_f64(0.0);
                uint64_t j = 0;
                for (; j + 4 <= N; j += 4) {
                    acc0 = vfmaq_f64(acc0, vld1q_f64(row + j + 0), vld1q_f64(delta_all + j + 0));
                    acc1 = vfmaq_f64(acc1, vld1q_f64(row + j + 2), vld1q_f64(delta_all + j + 2));
                }
                double acc = vaddvq_f64(vaddq_f64(acc0, acc1));
                for (; j < N; j++) acc += row[j] * delta_all[j];
                g_vec[m] = acc;
            }
            for (uint64_t m1 = 0; m1 < M; m1++) {
                const double *wrow = W_gmm + m1 * M;
                double acc = 0.0;
                for (uint64_t m2 = 0; m2 < M; m2++) acc += wrow[m2] * g_vec[m2];
                Q += g_vec[m1] * acc;
            }
        }
        Q_out[s] = Q;
        iters_out[s] = s_evals;
        total_evals += s_evals;
    }

    uint64_t t_end = read_cntvct();
    uint64_t freq = read_cntfrq();
    uint64_t ticks = t_end - t_start;
    double compute_ms = (double)ticks * 1000.0 / (double)freq;

    double Q_min = Q_out[0];
    for (uint64_t s = 1; s < S; s++) {
        if (isnan(Q_out[s]) || Q_out[s] < Q_min) Q_min = Q_out[s];
    }
    double max_share_err = 0.0;
    for (uint64_t j = 0; j < N; j++) {
        double e = fabs(shares_out[j] - s_obs[j]);
        if (isnan(e) || e > max_share_err) max_share_err = e;
    }

    int ofd = open(argv[2], O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) return 4;
    size_t written = 0;
    while (written < out_bytes) {
        ssize_t n = write(ofd, out_buf + written, out_bytes - written);
        if (n <= 0) {
            close(ofd);
            return 5;
        }
        written += (size_t)n;
    }
    close(ofd);

    printf("engine=c_neon_simd\n");
    printf("S=%llu N=%llu T=%llu I=%llu\n", (unsigned long long)S, (unsigned long long)N, (unsigned long long)T, (unsigned long long)I);
    printf("Q0=%.17g\n", Q_out[0]);
    printf("Q_min=%.17g\n", Q_min);
    printf("delta_0=%.17g\n", delta_out[0]);
    printf("delta_last=%.17g\n", delta_out[N - 1]);
    printf("max_share_err=%.17g\n", max_share_err);
    printf("total_evals=%llu\n", (unsigned long long)total_evals);
    printf("unconverged_markets=%llu\n", (unsigned long long)unconverged_markets);
    printf("converged=%d\n", unconverged_markets == 0 ? 1 : 0);
    printf("compute_ticks=%llu\n", (unsigned long long)ticks);
    printf("cntfrq_hz=%llu\n", (unsigned long long)freq);
    printf("compute_ms=%.17g\n", compute_ms);

    return 0;
}
