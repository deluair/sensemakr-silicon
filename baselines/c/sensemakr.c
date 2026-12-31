/*
 * Strict IEEE-754 C reference baseline for sensemakr-silicon.
 * Compiled with: clang -O3 -mcpu=native -Wall -Wextra -Werror -lm (NO -ffast-math).
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAGIC_IN_BYTES "SNMK0001"
#define MAGIC_OUT_BYTES "SNMO0001"
#define MAX_KX 32
#define MAX_P (3 + MAX_KX)
#define MAX_MG 101

typedef struct {
    char magic[8];
    uint64_t N;
    uint64_t K_x;
    uint64_t K_b;
    uint64_t M_g;
    uint64_t has_iv;
    double q;
    double t_crit;
    double kd;
    double ky;
    double oster_rmax;
    double oster_delta;
    double tau0;
    double grid_max_r2;
    double ar_crit;
    uint64_t reserved1;
} InHeader;

typedef struct {
    char magic[8];
    uint64_t N;
    uint64_t K_x;
    uint64_t K_b;
    uint64_t M_g;
    uint64_t has_iv;
    uint64_t dof;
    uint64_t ticks_compute;
    uint64_t cntfrq;
    uint64_t iv_ar_bounded;
    double ols_est;
    double ols_se;
    double ols_t;
    double partial_r2;
    double r2_full;
    double r2_short;
    double beta_short;
    double r2_dx;
    double rv_q;
    double rv_qa;
    double extreme_r2dz;
    double oster_rmax_eff;
    double oster_delta_star;
    double oster_beta_star;
    double oster_beta_approx;
    double iv_est;
    double iv_se;
    double iv_fs_f;
    double iv_rf_est;
    double iv_rf_t;
    double iv_rv_q;
    double iv_rv_qa;
    double iv_ar_ci_lo;
    double iv_ar_ci_hi;
    double iv_ext_r2wx;
    uint64_t reserved_out;
} OutHeader;

static inline uint64_t read_cntvct(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v));
    return v;
#else
    return 0;
#endif
}

static inline uint64_t read_cntfrq(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
#else
    return 1;
#endif
}

/* Invert p x p symmetric positive-definite matrix A into inv via partial-pivoted Gauss-Jordan. */
static int invert_matrix(int p, const double *A, double *inv) {
    double aug[MAX_P][2 * MAX_P];
    for (int i = 0; i < p; i++) {
        double row_max = 0.0;
        for (int j = 0; j < p; j++) {
            double v = A[i * p + j];
            if (!isfinite(v)) return -1;
            aug[i][j] = v;
            double av = fabs(v);
            if (av > row_max) row_max = av;
            aug[i][p + j] = (i == j) ? 1.0 : 0.0;
        }
        if (row_max <= 0.0) return -1;
    }

    for (int col = 0; col < p; col++) {
        int piv = col;
        double max_v = fabs(aug[col][col]);
        for (int r = col + 1; r < p; r++) {
            double v = fabs(aug[r][col]);
            if (v > max_v) {
                max_v = v;
                piv = r;
            }
        }
        if (max_v <= 1e-14) return -1;
        if (piv != col) {
            for (int j = 0; j < 2 * p; j++) {
                double tmp = aug[col][j];
                aug[col][j] = aug[piv][j];
                aug[piv][j] = tmp;
            }
        }
        double diag = aug[col][col];
        double inv_diag = 1.0 / diag;
        for (int j = 0; j < 2 * p; j++) {
            aug[col][j] *= inv_diag;
        }
        for (int r = 0; r < p; r++) {
            if (r == col) continue;
            double factor = aug[r][col];
            if (factor == 0.0) continue;
            for (int j = 0; j < 2 * p; j++) {
                aug[r][j] -= factor * aug[col][j];
            }
        }
    }

    for (int i = 0; i < p; i++) {
        for (int j = 0; j < p; j++) {
            inv[i * p + j] = aug[i][p + j];
        }
    }
    return 0;
}

static inline double rv_from_f(double f_val) {
    if (f_val <= 0.0) return 0.0;
    return 2 * f_val / (sqrt(4 + f_val*f_val) + f_val);
}

static inline double rv_alpha(double f, double c) {
    if (f > c && f*c > 1) return (f*f-c*c)/(1+f*f);
    return rv_from_f(f-c);
}

static inline double eval_cubic(double c3, double c2, double c1, double c0, double b) {
    return ((c3 * b + c2) * b + c1) * b + c0;
}

/* Bisect monotone cubic on [lo, hi] where f(lo) and f(hi) have opposite signs. */
static double bisect_cubic(double c3, double c2, double c1, double c0, double lo, double hi) {
    double flo = eval_cubic(c3, c2, c1, c0, lo);
    if (flo == 0.0) return lo;
    double fhi = eval_cubic(c3, c2, c1, c0, hi);
    if (fhi == 0.0) return hi;
    for (int it = 0; it < 80; it++) {
        double mid = 0.5 * (lo + hi);
        double fmid = eval_cubic(c3, c2, c1, c0, mid);
        if (fmid == 0.0) return mid;
        if ((flo < 0.0 && fmid < 0.0) || (flo > 0.0 && fmid > 0.0)) {
            lo = mid;
            flo = fmid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

/* Find all real roots of c3*b^3 + c2*b^2 + c1*b + c0 = 0 via critical-point intervals, return min |b|. */
static double solve_oster_cubic(
    double sigma_y2,
    double sigma_d2,
    double tau_x,
    double delta_beta,
    double delta_r,
    double delta_max,
    double delta
) {
    double c3 = (delta - 1.0) * tau_x * (sigma_d2 - tau_x);
    double c2 = (delta - 2.0) * tau_x * sigma_d2 * delta_beta;
    double c1 = delta * (sigma_d2 - tau_x) * sigma_y2 * delta_max
                - tau_x * (sigma_y2 * delta_r + sigma_d2 * delta_beta * delta_beta);
    double c0 = delta * sigma_d2 * delta_beta * sigma_y2 * delta_max;

    int remaining = 2048;
    double scale = fabs(c2) + fabs(c1) + fabs(c0) + 1.0;
    if (fabs(c3) <= 1e-14 * scale) {
        if (fabs(c2) <= 1e-14 * (fabs(c1) + fabs(c0) + 1.0)) {
            return (fabs(c1) > 0.0) ? (-c0 / c1) : NAN;
        }
        double disc = c1 * c1 - 4.0 * c2 * c0;
        if (disc < 0.0) return NAN;
        double sd = sqrt(disc);
        double denom = c1 + copysign(sd, c1);
        return denom ? -2*c0/denom : 0;
    }

    /* Normalize so c3 > 0 */
    if (c3 < 0.0) {
        c3 = -c3;
        c2 = -c2;
        c1 = -c1;
        c0 = -c0;
    }

    /* Derivative 3*c3*b^2 + 2*c2*b + c1 = 0 */
    double disc_d = c2 * c2 - 3.0 * c3 * c1;
    double roots[3];
    int n_roots = 0;

    if (disc_d <= 0.0) {
        /* Strictly increasing on (-inf, +inf): 1 unique real root */
        double step = 1.0;
        double lo = 0.0, hi = 0.0;
        double f0 = c0;
        if (f0 == 0.0) return 0.0;
        if (f0 > 0.0) {
            hi = 0.0;
            lo = -step;
            while (eval_cubic(c3, c2, c1, c0, lo) > 0.0) {
                if (--remaining == 0) return NAN;
                hi = lo;
                lo *= 2.0;
            }
        } else {
            lo = 0.0;
            hi = step;
            while (eval_cubic(c3, c2, c1, c0, hi) < 0.0) {
                if (--remaining == 0) return NAN;
                lo = hi;
                hi *= 2.0;
            }
        }
        return bisect_cubic(c3, c2, c1, c0, lo, hi);
    }

    double sd = sqrt(disc_d);
    double r1 = (-c2 - sd) / (3.0 * c3);
    double r2 = (-c2 + sd) / (3.0 * c3);
    double f1 = eval_cubic(c3, c2, c1, c0, r1);
    double f2 = eval_cubic(c3, c2, c1, c0, r2);

    /* Interval (-inf, r1]: f(-inf) = -inf, f(r1) = f1 */
    if (f1 >= 0.0) {
        double lo = r1 - 1.0;
        while (eval_cubic(c3, c2, c1, c0, lo) > 0.0) {
            if (--remaining == 0) return NAN;
            lo = r1 - 2.0 * (r1 - lo);
        }
        roots[n_roots++] = bisect_cubic(c3, c2, c1, c0, lo, r1);
    }
    /* Interval [r1, r2] */
    if ((f1 <= 0.0 && f2 >= 0.0) || (f1 >= 0.0 && f2 <= 0.0)) {
        roots[n_roots++] = bisect_cubic(c3, c2, c1, c0, r1, r2);
    }
    /* Interval [r2, +inf): f(+inf) = +inf */
    if (f2 <= 0.0) {
        double hi = r2 + 1.0;
        while (eval_cubic(c3, c2, c1, c0, hi) < 0.0) {
            if (--remaining == 0) return NAN;
            hi = r2 + 2.0 * (hi - r2);
        }
        roots[n_roots++] = bisect_cubic(c3, c2, c1, c0, r2, hi);
    }

    if (n_roots == 0) return NAN;
    double best = roots[0];
    for (int i = 1; i < n_roots; i++) {
        if (fabs(roots[i]) < fabs(best)) best = roots[i];
    }
    return best;
}

static int write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t rem = len;
    while (rem > 0) {
        ssize_t w = write(fd, p, rem);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return -1;
        }
        p += (size_t)w;
        rem -= (size_t)w;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input.bin> <output.bin>\n", argv[0]);
        return 1;
    }

    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) return 2;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(InHeader)) {
        close(fd);
        return 2;
    }
    size_t fsize = (size_t)st.st_size;
    void *mapped = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return 2;

    const InHeader *hdr = (const InHeader *)mapped;
    if (memcmp(hdr->magic, MAGIC_IN_BYTES, 8) != 0) {
        munmap(mapped, fsize);
        return 4;
    }

    uint64_t N = hdr->N;
    uint64_t K_x = hdr->K_x;
    uint64_t K_b = hdr->K_b;
    uint64_t M_g = hdr->M_g;
    uint64_t has_iv = hdr->has_iv;

    if (K_x == 0 || K_x > MAX_KX || N >= (1ULL << 55) || N < K_x + 3 || has_iv > 1 || K_b > K_x || M_g == 0 || M_g > MAX_MG) {
        munmap(mapped, fsize);
        return 3;
    }

    uint64_t P_all = 2 + has_iv + K_x;
    size_t expected_size = sizeof(InHeader) + (size_t)P_all * (size_t)N * sizeof(double)
                           + (size_t)K_b * sizeof(uint64_t);
    if (fsize != expected_size) {
        munmap(mapped, fsize);
        return 3;
    }

    if (!isfinite(hdr->q) || hdr->q <= 0.0 || !isfinite(hdr->ar_crit) || hdr->ar_crit < 0.0 ||
        !isfinite(hdr->t_crit) || hdr->t_crit < 0.0 ||
        !isfinite(hdr->kd) || hdr->kd < 0.0 ||
        !isfinite(hdr->ky) || hdr->ky < 0.0 ||
        !isfinite(hdr->oster_rmax) || !isfinite(hdr->oster_delta) ||
        !isfinite(hdr->tau0) ||
        !isfinite(hdr->grid_max_r2) || hdr->grid_max_r2 < 0.0 || hdr->grid_max_r2 >= 1.0) {
        munmap(mapped, fsize);
        return 3;
    }

    const double *cols[MAX_P];
    const uint8_t *base = (const uint8_t *)mapped + sizeof(InHeader);
    for (uint64_t c = 0; c < P_all; c++) {
        cols[c] = (const double *)(base + c * N * sizeof(double));
    }
    const uint64_t *bench_idx = (const uint64_t *)(base + P_all * N * sizeof(double));
    for (uint64_t b = 0; b < K_b; b++) {
        if (bench_idx[b] >= K_x) {
            munmap(mapped, fsize);
            return 3;
        }
    }

    /* Validate all input values are finite */
    for (uint64_t c = 0; c < P_all; c++) {
        const double *col = cols[c];
        for (uint64_t i = 0; i < N; i++) {
            if (!isfinite(col[i])) {
                munmap(mapped, fsize);
                return 3;
            }
        }
    }

    uint64_t t0 = read_cntvct();
    uint64_t freq = read_cntfrq();

    /* 1. Means and centered moments for Y and D */
    const double *y_col = cols[0];
    const double *d_col = cols[1];
    double sum_y = 0.0, sum_d = 0.0;
    for (uint64_t i = 0; i < N; i++) {
        sum_y += y_col[i];
        sum_d += d_col[i];
    }
    double inv_n = 1.0 / (double)N;
    double mean_y = sum_y * inv_n;
    double mean_d = sum_d * inv_n;

    double tss_y = 0.0, tss_d = 0.0, cov_yd = 0.0;
    for (uint64_t i = 0; i < N; i++) {
        double dy = y_col[i] - mean_y;
        double dd = d_col[i] - mean_d;
        tss_y += dy * dy;
        tss_d += dd * dd;
        cov_yd += dy * dd;
    }
    if (tss_y <= 0.0 || tss_d <= 0.0) {
        munmap(mapped, fsize);
        return 5;
    }
    double beta_short = cov_yd / tss_d;
    double r2_short = (cov_yd * cov_yd) / (tss_d * tss_y);

    /* 2. Symmetric Gram matrix G = M^T M */
    double G[MAX_P][MAX_P];
    for (uint64_t a = 0; a < P_all; a++) {
        const double *ca = cols[a];
        for (uint64_t b = a; b < P_all; b++) {
            const double *cb = cols[b];
            double acc = 0.0;
            /* Enable native SIMD reduction without disabling NaN checks. */
            for (uint64_t start = 0; start < N; start += 1024) {
                uint64_t end = start + 1024 < N ? start + 1024 : N;
                double sum = 0;
                #pragma clang loop vectorize(enable) interleave_count(4)
                for (uint64_t i = start; i < end; i++) sum += ca[i] * cb[i];
                acc += sum;
            }
            G[a][b] = acc;
            G[b][a] = acc;
        }
    }

    /* 3. Full OLS Y ~ D + X (indices in M: 1, then (2+has_iv)..P_all-1) */
    int p_w = (int)(1 + K_x);
    int x_start = (int)(2 + has_iv);
    int w_map[MAX_P];
    w_map[0] = 1;
    for (uint64_t j = 0; j < K_x; j++) w_map[1 + j] = x_start + (int)j;

    double WtW[MAX_P * MAX_P], WtW_inv[MAX_P * MAX_P], Wty[MAX_P], beta_ols[MAX_P];
    for (int i = 0; i < p_w; i++) {
        Wty[i] = G[0][w_map[i]];
        for (int j = 0; j < p_w; j++) {
            WtW[i * p_w + j] = G[w_map[i]][w_map[j]];
        }
    }
    if (invert_matrix(p_w, WtW, WtW_inv) != 0) {
        munmap(mapped, fsize);
        return 6;
    }
    double rss_ols = G[0][0];
    for (int i = 0; i < p_w; i++) {
        double s = 0.0;
        for (int j = 0; j < p_w; j++) s += WtW_inv[i * p_w + j] * Wty[j];
        beta_ols[i] = s;
        rss_ols -= s * Wty[i];
    }
    if (rss_ols <= 0.0) {
        munmap(mapped, fsize);
        return 6;
    }

    double dof_f = (double)(N - K_x - 1);
    double dof_d_f = (double)(N - K_x);
    double ols_est = beta_ols[0];
    double ols_se = sqrt((rss_ols / dof_f) * WtW_inv[0]);
    double ols_t = ols_est / ols_se;
    double partial_r2 = (ols_t * ols_t) / (ols_t * ols_t + dof_f);
    double r2_full = 1.0 - rss_ols / tss_y;

    /* 4. Auxiliary D ~ X */
    int kx_i = (int)K_x;
    double XtX[MAX_KX * MAX_KX], XtX_inv[MAX_KX * MAX_KX], Xtd[MAX_KX], delta_dx[MAX_KX];
    for (int i = 0; i < kx_i; i++) {
        Xtd[i] = G[1][x_start + i];
        for (int j = 0; j < kx_i; j++) {
            XtX[i * kx_i + j] = G[x_start + i][x_start + j];
        }
    }
    if (invert_matrix(kx_i, XtX, XtX_inv) != 0) {
        munmap(mapped, fsize);
        return 6;
    }
    double rss_dx = G[1][1];
    for (int i = 0; i < kx_i; i++) {
        double s = 0.0;
        for (int j = 0; j < kx_i; j++) s += XtX_inv[i * kx_i + j] * Xtd[j];
        delta_dx[i] = s;
        rss_dx -= s * Xtd[i];
    }
    if (rss_dx <= 0.0) {
        munmap(mapped, fsize);
        return 6;
    }
    double r2_dx = K_x == 1 ? 0.0 : 1.0 - rss_dx / tss_d;

    /* 5. Cinelli & Hazlett (2020) OLS Sensitivity */
    double f_val = fabs(ols_t) / sqrt(dof_f);
    double f_q = hdr->q * f_val;
    double f_crit = hdr->t_crit / sqrt(dof_f - 1.0);
    double rv_q = rv_from_f(f_q);
    double rv_qa = rv_alpha(f_q, f_crit);
    double extreme_r2dz = (f_q * f_q) / (1.0 + f_q * f_q);

    /* 6. Oster (2019 JBES) Bridge */
    double rmax_eff = (hdr->oster_rmax > 0.0) ? hdr->oster_rmax : fmin(1.0, 1.3 * r2_full);
    double sigma_y2 = tss_y * inv_n;
    double sigma_d2 = tss_d * inv_n;
    double tau_x = sigma_d2 * (1.0 - r2_dx);
    double delta_beta = beta_short - ols_est;
    double delta_r = r2_full - r2_short;
    double delta_max = rmax_eff - r2_full;
    double oster_beta_approx = delta_r <= 1e-14 ? NAN : ols_est - hdr->oster_delta * delta_beta * (delta_max / delta_r);
    double b_star = delta_r <= 1e-14 ? NAN : solve_oster_cubic(
        sigma_y2, sigma_d2, tau_x, delta_beta, delta_r, delta_max, hdr->oster_delta
    );
    double oster_beta_star = ols_est - b_star;
    double b_t = ols_est - hdr->tau0;
    double num_d = b_t * tau_x * (sigma_y2 * delta_r + sigma_d2 * (delta_beta + b_t) * (delta_beta + b_t)
                                  - b_t * b_t * tau_x);
    double den_d = (sigma_d2 * delta_beta + (sigma_d2 - tau_x) * b_t)
                   * (sigma_y2 * delta_max + b_t * b_t * tau_x);
    double oster_delta_star = (delta_r > 1e-14 && fabs(den_d) > 0.0) ? (num_d / den_d) : NAN;

    /* 7. Benchmark covariates */
    double sign_tau = (ols_est >= 0.0) ? 1.0 : -1.0;
    double se_scale_adj = ols_se * sqrt(dof_f / (dof_f - 1.0));
    double bias_scale = ols_se * sqrt(dof_f);

    double *bench_out = NULL;
    if (K_b > 0) {
        bench_out = (double *)malloc((size_t)K_b * 10 * sizeof(double));
        if (!bench_out) {
            munmap(mapped, fsize);
            return 3;
        }
    }
    for (uint64_t b = 0; b < K_b; b++) {
        int j = (int)bench_idx[b];
        double se_yx_j = sqrt((rss_ols / dof_f) * WtW_inv[(1 + j) * p_w + (1 + j)]);
        double t_yx_j = beta_ols[1 + j] / se_yx_j;
        double r2_yx_j = (t_yx_j * t_yx_j) / (t_yx_j * t_yx_j + dof_f);

        double se_dx_j = sqrt((rss_dx / dof_d_f) * XtX_inv[j * kx_i + j]);
        double t_dx_j = delta_dx[j] / se_dx_j;
        double r2_dx_j = (t_dx_j * t_dx_j) / (t_dx_j * t_dx_j + dof_d_f);

        double inf_r2dz = fmin(hdr->kd * r2_dx_j, 1.0 - 1e-12);
        double inf_r2yz = fmin(hdr->ky * r2_yx_j, 1.0);
        double inf_bf = sqrt(inf_r2yz * inf_r2dz / (1.0 - inf_r2dz));
        double inf_est = ols_est - sign_tau * (bias_scale * inf_bf);
        double inf_se = se_scale_adj * sqrt((1.0 - inf_r2yz) / (1.0 - inf_r2dz));
        double inf_t = (inf_se > 0.0) ? ((inf_est - hdr->tau0) / inf_se) : NAN;

        double frm_r2dz = fmin(hdr->kd * r2_dx_j / (1.0 - r2_dx_j), 1.0 - 1e-12);
        double b2 = fmin(hdr->kd * r2_dx_j, 1.0 - 1e-12);
        double rho_xz_sq = fmin((r2_dx_j / (1.0 - r2_dx_j)) * (b2 / (1.0 - b2)), 1.0 - 1e-12);
        double rho_xz = sqrt(rho_xz_sq);
        double eta = ((sqrt(hdr->ky) + rho_xz) / sqrt(1.0 - rho_xz_sq))
                     * sqrt(r2_yx_j / (1.0 - r2_yx_j));
        double frm_r2yz = fmin(1.0, eta * eta);
        double frm_bf = sqrt(frm_r2yz * frm_r2dz / (1.0 - frm_r2dz));
        double frm_est = ols_est - sign_tau * (bias_scale * frm_bf);
        double frm_se = se_scale_adj * sqrt((1.0 - frm_r2yz) / (1.0 - frm_r2dz));
        double frm_t = (frm_se > 0.0) ? ((frm_est - hdr->tau0) / frm_se) : NAN;

        double *row = bench_out + b * 10;
        row[0] = r2_dx_j;
        row[1] = r2_yx_j;
        row[2] = inf_r2dz;
        row[3] = inf_r2yz;
        row[4] = inf_est;
        row[5] = inf_t;
        row[6] = frm_r2dz;
        row[7] = frm_r2yz;
        row[8] = frm_est;
        row[9] = frm_t;
    }

    /* 8. Contour grids */
    size_t g_n = (size_t)M_g * (size_t)M_g;
    double *grid_adj_est = (double *)malloc(g_n * sizeof(double));
    double *grid_adj_se = (double *)malloc(g_n * sizeof(double));
    double *grid_adj_t = (double *)malloc(g_n * sizeof(double));
    if (!grid_adj_est || !grid_adj_se || !grid_adj_t) {
        free(bench_out);
        free(grid_adj_est);
        free(grid_adj_se);
        free(grid_adj_t);
        munmap(mapped, fsize);
        return 3;
    }

    double g_step = (M_g > 1) ? (hdr->grid_max_r2 / (double)(M_g - 1)) : 0.0;
    for (uint64_t i = 0; i < M_g; i++) {
        double r2d = (double)i * g_step;
        double inv_1mr2d = 1.0 / (1.0 - r2d);
        for (uint64_t j = 0; j < M_g; j++) {
            double r2y = (double)j * g_step;
            double bf = sqrt(r2y * r2d * inv_1mr2d);
            double est = ols_est - sign_tau * (bias_scale * bf);
            double se = se_scale_adj * sqrt((1.0 - r2y) * inv_1mr2d);
            size_t idx = (size_t)i * (size_t)M_g + (size_t)j;
            grid_adj_est[idx] = est;
            grid_adj_se[idx] = se;
            grid_adj_t[idx] = (est - hdr->tau0) / se;
        }
    }

    /* 9. 2SLS / IV & Anderson-Rubin Sensitivity */
    OutHeader out_hdr;
    memset(&out_hdr, 0, sizeof(out_hdr));
    memcpy(out_hdr.magic, MAGIC_OUT_BYTES, 8);
    out_hdr.N = N;
    out_hdr.K_x = K_x;
    out_hdr.K_b = K_b;
    out_hdr.M_g = M_g;
    out_hdr.has_iv = has_iv;
    out_hdr.dof = (uint64_t)(N - K_x - 1);
    out_hdr.ols_est = ols_est;
    out_hdr.ols_se = ols_se;
    out_hdr.ols_t = ols_t;
    out_hdr.partial_r2 = partial_r2;
    out_hdr.r2_full = r2_full;
    out_hdr.r2_short = r2_short;
    out_hdr.beta_short = beta_short;
    out_hdr.r2_dx = r2_dx;
    out_hdr.rv_q = rv_q;
    out_hdr.rv_qa = rv_qa;
    out_hdr.extreme_r2dz = extreme_r2dz;
    out_hdr.oster_rmax_eff = rmax_eff;
    out_hdr.oster_delta_star = oster_delta_star;
    out_hdr.oster_beta_star = oster_beta_star;
    out_hdr.oster_beta_approx = oster_beta_approx;

    double *grid_iv_ar_t = NULL;
    double *grid_iv_est_lo = NULL;
    double *grid_iv_est_hi = NULL;

    if (has_iv) {
        /* 3x3 Schur complement S = G_UU - G_UX * XtX_inv * G_XU */
        double S[3][3];
        for (int a = 0; a < 3; a++) {
            for (int b = a; b < 3; b++) {
                double corr = 0.0;
                for (int r = 0; r < kx_i; r++) {
                    double tmp = 0.0;
                    for (int c = 0; c < kx_i; c++) {
                        tmp += XtX_inv[r * kx_i + c] * G[x_start + c][b];
                    }
                    corr += G[a][x_start + r] * tmp;
                }
                S[a][b] = G[a][b] - corr;
                S[b][a] = S[a][b];
            }
        }

        double S_YY = S[0][0], S_YD = S[0][1], S_YW = S[0][2];
        double S_DD = S[1][1], S_DW = S[1][2], S_WW = S[2][2];
        if (S_WW <= 0.0 || fabs(S_DW) <= 1e-14 * sqrt(S_DD * S_WW)) {
            free(bench_out);
            free(grid_adj_est);
            free(grid_adj_se);
            free(grid_adj_t);
            munmap(mapped, fsize);
            return 6;
        }

        double pi_hat = S_DW / S_WW;
        double rss_fs = S_DD - pi_hat * pi_hat * S_WW;
        double gamma_hat = S_YW / S_WW;
        double rss_rf = S_YY - gamma_hat * gamma_hat * S_WW;
        double iv_est = S_YW / S_DW;
        double rss_iv = S_YY - 2.0 * iv_est * S_YD + iv_est * iv_est * S_DD;

        double S_YY_0 = S_YY - 2.0 * hdr->tau0 * S_YD + hdr->tau0 * hdr->tau0 * S_DD;
        double S_YW_0 = S_YW - hdr->tau0 * S_DW;
        double g0 = S_YW_0 / S_WW;
        double rss0 = S_YY_0 - g0 * g0 * S_WW;
        if (rss_fs <= 0.0 || rss_rf <= 0.0 || rss_iv <= 0.0 || rss0 <= 0.0) {
            free(bench_out);
            free(grid_adj_est);
            free(grid_adj_se);
            free(grid_adj_t);
            munmap(mapped, fsize);
            return 6;
        }

        double se_fs = sqrt(rss_fs / (dof_f * S_WW));
        double t_fs = pi_hat / se_fs;
        double se_rf = sqrt(rss_rf / (dof_f * S_WW));
        double t_rf = gamma_hat / se_rf;
        double iv_se = sqrt(rss_iv / dof_f) * sqrt(S_WW) / fabs(S_DW);

        double se0 = sqrt(rss0 / (dof_f * S_WW));
        double h = (1-hdr->q)*iv_est;
        double phi = S_YW-h*S_DW;
        double f_ar = fabs(phi)/sqrt((S_YY-2*h*S_YD+h*h*S_DD)*S_WW-phi*phi);
        double fq_ar = fmin(f_ar, fabs(t_fs)/sqrt(dof_f));

        out_hdr.iv_est = iv_est;
        out_hdr.iv_se = iv_se;
        out_hdr.iv_fs_f = t_fs * t_fs;
        out_hdr.iv_rf_est = gamma_hat;
        out_hdr.iv_rf_t = t_rf;
        out_hdr.iv_rv_q = rv_from_f(fq_ar);
        out_hdr.iv_rv_qa = rv_alpha(fq_ar, f_crit);
        out_hdr.iv_ext_r2wx = (fq_ar * fq_ar) / (1.0 + fq_ar * fq_ar);

        double dw2_w = (S_DW * S_DW) / S_WW;
        double ywdw_w = (S_YW * S_DW) / S_WW;
        double q_num = dw2_w * rss_iv;
        double q_det = S_DD * S_YY - S_YD * S_YD;

        double c_ci = (hdr->ar_crit ? hdr->ar_crit : hdr->t_crit) / sqrt(dof_f);
        double c2 = c_ci * c_ci;
        double A_ci = (1.0 + c2) * dw2_w - c2 * S_DD;
        double H_ci = (1.0 + c2) * ywdw_w - c2 * S_YD;
        double disc_half_ci = c2 * ((1.0 + c2) * q_num - c2 * q_det);
        if (A_ci > 0.0 && disc_half_ci >= 0.0) {
            double sd_ci = sqrt(disc_half_ci);
            out_hdr.iv_ar_bounded = 1;
            out_hdr.iv_ar_ci_lo = (H_ci - sd_ci) / A_ci;
            out_hdr.iv_ar_ci_hi = (H_ci + sd_ci) / A_ci;
        } else {
            out_hdr.iv_ar_bounded = 0;
            out_hdr.iv_ar_ci_lo = NAN;
            out_hdr.iv_ar_ci_hi = NAN;
        }

        grid_iv_ar_t = (double *)malloc(g_n * sizeof(double));
        grid_iv_est_lo = (double *)malloc(g_n * sizeof(double));
        grid_iv_est_hi = (double *)malloc(g_n * sizeof(double));
        if (!grid_iv_ar_t || !grid_iv_est_lo || !grid_iv_est_hi) {
            free(bench_out);
            free(grid_adj_est);
            free(grid_adj_se);
            free(grid_adj_t);
            free(grid_iv_ar_t);
            free(grid_iv_est_lo);
            free(grid_iv_est_hi);
            munmap(mapped, fsize);
            return 3;
        }

        double sign_g0 = (g0 >= 0.0) ? 1.0 : -1.0;
        double bias0_scale = se0 * sqrt(dof_f);
        double se0_scale_adj = se0 * sqrt(dof_f / (dof_f - 1.0));

        for (uint64_t i = 0; i < M_g; i++) {
            double r2w = (double)i * g_step;
            double inv_1mr2w = 1.0 / (1.0 - r2w);
            for (uint64_t j = 0; j < M_g; j++) {
                double r2y = (double)j * g_step;
                double c2_g = r2y * r2w * inv_1mr2w;
                double bf = sqrt(c2_g);
                double g0_adj = g0 - sign_g0 * (bias0_scale * bf);
                double se0_adj = se0_scale_adj * sqrt((1.0 - r2y) * inv_1mr2w);
                size_t idx = (size_t)i * (size_t)M_g + (size_t)j;
                grid_iv_ar_t[idx] = g0_adj / se0_adj;

                double A_g = (1.0 + c2_g) * dw2_w - c2_g * S_DD;
                double H_g = (1.0 + c2_g) * ywdw_w - c2_g * S_YD;
                double disc_half_g = c2_g * ((1.0 + c2_g) * q_num - c2_g * q_det);
                if (A_g > 0.0 && disc_half_g >= 0.0) {
                    double sd_g = sqrt(disc_half_g);
                    grid_iv_est_lo[idx] = (H_g - sd_g) / A_g;
                    grid_iv_est_hi[idx] = (H_g + sd_g) / A_g;
                } else {
                    grid_iv_est_lo[idx] = NAN;
                    grid_iv_est_hi[idx] = NAN;
                }
            }
        }
    }

    uint64_t t1 = read_cntvct();
    out_hdr.ticks_compute = t1 - t0;
    out_hdr.cntfrq = freq;

    int out_fd = open(argv[2], O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) {
        free(bench_out);
        free(grid_adj_est);
        free(grid_adj_se);
        free(grid_adj_t);
        free(grid_iv_ar_t);
        free(grid_iv_est_lo);
        free(grid_iv_est_hi);
        munmap(mapped, fsize);
        return 4;
    }

    int err = 0;
    err |= write_all(out_fd, &out_hdr, sizeof(out_hdr));
    if (K_b > 0) err |= write_all(out_fd, bench_out, (size_t)K_b * 10 * sizeof(double));
    err |= write_all(out_fd, grid_adj_est, g_n * sizeof(double));
    err |= write_all(out_fd, grid_adj_se, g_n * sizeof(double));
    err |= write_all(out_fd, grid_adj_t, g_n * sizeof(double));
    if (has_iv) {
        err |= write_all(out_fd, grid_iv_ar_t, g_n * sizeof(double));
        err |= write_all(out_fd, grid_iv_est_lo, g_n * sizeof(double));
        err |= write_all(out_fd, grid_iv_est_hi, g_n * sizeof(double));
    }
    close(out_fd);

    free(bench_out);
    free(grid_adj_est);
    free(grid_adj_se);
    free(grid_adj_t);
    free(grid_iv_ar_t);
    free(grid_iv_est_lo);
    free(grid_iv_est_hi);
    munmap(mapped, fsize);

    if (err != 0) return 5;
    return 0;
}
