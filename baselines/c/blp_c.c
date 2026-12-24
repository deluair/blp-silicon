/*
 * Matched-algorithm C baseline for BLP (1995) random-coefficients logit
 * market-share contraction mapping + Varadhan-Roland (2008) SQUAREM-3 + GMM sweep.
 *
 * Compiled in two strict-IEEE-754 configurations from the exact same source:
 *   1. Scalar-libm C: clang -O3 -mcpu=native -lm -o baselines/c/blp_c baselines/c/blp_c.c
 *   2. Vector-libm C: clang -O3 -mcpu=native -fveclib=Darwin_libsystem_m \
 *                     -DENGINE_NAME=\"c_veclib\" -lm -o baselines/c/blp_c_veclib baselines/c/blp_c.c
 *
 * Implements full overflow-checked input bounds validation, NaN-safe convergence
 * and share-error checks, and explicit `converged` / `unconverged_markets` status.
 */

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

#ifndef ENGINE_NAME
#define ENGINE_NAME "c_o3"
#endif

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

/* Single stabilized BLP contraction evaluation F(delta) -> delta_next.
 * Returns NaN-propagating max_j |delta_next[j] - delta[j]|.
 */
static double blp_contract_step(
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
    for (uint64_t j = 0; j < J; j++) {
        x[j] = exp(delta[j] - d_shift);
    }
    double s_shift = exp(-d_shift);

    for (uint64_t i = 0; i < I; i++) {
        D[i] = b[i] * s_shift;
    }
    for (uint64_t j = 0; j < J; j++) {
        double xj = x[j];
        const double *Aj = A + j * I;
        for (uint64_t i = 0; i < I; i++) {
            D[i] += xj * Aj[i];
        }
    }
    for (uint64_t i = 0; i < I; i++) {
        D[i] = w[i] / D[i]; /* D now holds r_i = w_i / D_i */
    }

    double max_diff = 0.0;
    for (uint64_t j = 0; j < J; j++) {
        const double *Aj = A + j * I;
        double phi = 0.0;
        for (uint64_t i = 0; i < I; i++) {
            phi += Aj[i] * D[i];
        }
        double dn = log_s[j] - log(phi) + d_shift;
        delta_next[j] = dn;
        if (shares_out) {
            shares_out[j] = x[j] * phi;
        }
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
    if (hdr->magic != BLP_MAGIC) {
        fprintf(stderr, "Bad magic\n");
        return 3;
    }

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
        fprintf(stderr, "Invalid header dimensions or tolerance\n");
        return 3;
    }

    /* Overflow-checked section bounds validation before reading payload */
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

    /* Validate strictly monotonic market offsets spanning [0, N] */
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

    /* Scratch buffers (overflow-checked) */
    uint64_t a_bytes = 0;
    if (checked_mul_u64(J_max, I, &tmp) || checked_mul_u64(tmp, sizeof(double), &a_bytes)) return 3;
    double *A = (double *)aligned_alloc(64, align64((size_t)a_bytes + 64));
    double *c_col = (double *)aligned_alloc(64, align64(I * sizeof(double) + 64));
    double *b_vec = (double *)aligned_alloc(64, align64(I * sizeof(double) + 64));
    double *D_vec = (double *)aligned_alloc(64, align64(I * sizeof(double) + 64));
    double *x_vec = (double *)aligned_alloc(64, align64(J_max * sizeof(double) + 64));
    double *d_cur = (double *)aligned_alloc(64, align64(J_max * sizeof(double) + 64));
    double *d1 = (double *)aligned_alloc(64, align64(J_max * sizeof(double) + 64));
    double *d2 = (double *)aligned_alloc(64, align64(J_max * sizeof(double) + 64));
    double *d_try = (double *)aligned_alloc(64, align64(J_max * sizeof(double) + 64));
    double *d_new = (double *)aligned_alloc(64, align64(J_max * sizeof(double) + 64));
    double *delta_all = (double *)aligned_alloc(64, align64(N * sizeof(double) + 64));
    double *g_vec = (double *)aligned_alloc(64, align64((M + 8) * sizeof(double)));
    if (!A || !c_col || !b_vec || !D_vec || !x_vec || !d_cur || !d1 || !d2 || !d_try || !d_new ||
        !delta_all || !g_vec) {
        return 6;
    }

    /* Output buffers: Q_out[S], delta_out[N], shares_out[N], iters_out[S] */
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

            /* 1. Precompute mu[j, i] in A and column maxima c_col[i] = max(0, max_j mu[j, i]) */
            for (uint64_t i = 0; i < I; i++) c_col[i] = 0.0;
            for (uint64_t j = 0; j < J; j++) {
                double *Aj = A + j * I;
                const double *X2j = X2_t + j * K;
                double c0 = theta[0] * X2j[0];
                const double *V0 = V_t;
                for (uint64_t i = 0; i < I; i++) Aj[i] = c0 * V0[i];
                for (uint64_t k = 1; k < K; k++) {
                    double ck = theta[k] * X2j[k];
                    if (ck == 0.0) continue;
                    const double *Vk = V_t + k * I;
                    for (uint64_t i = 0; i < I; i++) Aj[i] += ck * Vk[i];
                }
                for (uint64_t i = 0; i < I; i++) {
                    if (isnan(Aj[i]) || Aj[i] > c_col[i]) c_col[i] = Aj[i];
                }
            }
            for (uint64_t i = 0; i < I; i++) {
                b_vec[i] = exp(-c_col[i]);
            }
            for (uint64_t j = 0; j < J; j++) {
                double *Aj = A + j * I;
                for (uint64_t i = 0; i < I; i++) {
                    Aj[i] = exp(Aj[i] - c_col[i]);
                }
            }

            /* 2. NaN-safe SQUAREM-3 contraction mapping */
            memcpy(d_cur, delta_init + a, J * sizeof(double));
            uint64_t m_evals = 0;
            int converged = 0;

            for (uint64_t it = 0; it < max_iters; it++) {
                double diff1 = blp_contract_step(J, I, d_cur, A, b_vec, w_t, log_s_t, x_vec, D_vec, d1, NULL);
                m_evals++;
                if (isfinite(diff1) && diff1 <= tol) {
                    memcpy(d_cur, d1, J * sizeof(double));
                    converged = 1;
                    break;
                }

                double diff2 = blp_contract_step(J, I, d1, A, b_vec, w_t, log_s_t, x_vec, D_vec, d2, NULL);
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

                double diff_new = blp_contract_step(J, I, d_try, A, b_vec, w_t, log_s_t, x_vec, D_vec, d_new, NULL);
                m_evals++;

                int ok = isfinite(diff_new);
                for (uint64_t j = 0; ok && j < J; j++) {
                    if (!isfinite(d_new[j]) || fabs(d_new[j]) >= 100.0) {
                        ok = 0;
                    }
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

            if (!converged) {
                unconverged_markets++;
            }

            memcpy(delta_all + a, d_cur, J * sizeof(double));
            if (s == 0) {
                memcpy(delta_out + a, d_cur, J * sizeof(double));
                blp_contract_step(J, I, d_cur, A, b_vec, w_t, log_s_t, x_vec, D_vec, d1, shares_out + a);
            }
            s_evals += m_evals;
        }

        /* 3. Concentrated BLP 1-step GMM objective: g = M_iv * delta, Q = g^T W_gmm g */
        double Q = 0.0;
        if (M > 0) {
            for (uint64_t m = 0; m < M; m++) {
                const double *row = M_iv + m * N;
                double acc = 0.0;
                for (uint64_t j = 0; j < N; j++) {
                    acc += row[j] * delta_all[j];
                }
                g_vec[m] = acc;
            }
            for (uint64_t m1 = 0; m1 < M; m1++) {
                const double *wrow = W_gmm + m1 * M;
                double acc = 0.0;
                for (uint64_t m2 = 0; m2 < M; m2++) {
                    acc += wrow[m2] * g_vec[m2];
                }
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
    if (ofd < 0) {
        perror("open output");
        return 4;
    }
    size_t written = 0;
    while (written < out_bytes) {
        ssize_t n = write(ofd, out_buf + written, out_bytes - written);
        if (n <= 0) {
            perror("write output");
            close(ofd);
            return 5;
        }
        written += (size_t)n;
    }
    close(ofd);

    printf("engine=%s\n", ENGINE_NAME);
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
