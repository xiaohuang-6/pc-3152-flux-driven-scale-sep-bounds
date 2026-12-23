// PC-003152: Global flux-driven vs local fixed-gradient modified Hasegawa-Wakatani / ITG-TEM
// 3-field (n, T_i, Omega) turbulence with non-adiabatic kinetic-electron coupling (alpha),
// magnetic curvature drive (kappa_d), Arakawa energy/enstrophy-conserving Poisson bracket,
// exact FFT-y + Thomas-x / FFT-xy Poisson solver, and OpenMP parallelization.
//
// Outputs structured JSON comparing global flux-driven profiles, fluxes, stiffness,
// avalanche statistics, E x B staircase diagnostics, and turbulence spreading against
// matched local fixed-gradient simulations at the emergent mean gradients.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <omp.h>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static constexpr double PI = 3.14159265358979323846;

// In-place radix-2 Cooley-Tukey FFT (n must be power of 2).
static void fft1d(std::vector<std::complex<double>>& a, bool inverse) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        double ang = (inverse ? 2.0 : -2.0) * PI / static_cast<double>(len);
        std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            size_t half = len >> 1;
            for (size_t j = 0; j < half; ++j) {
                std::complex<double> u = a[i + j];
                std::complex<double> v = a[i + j + half] * w;
                a[i + j] = u + v;
                a[i + j + half] = u - v;
                w *= wlen;
            }
        }
    }
    if (inverse) {
        double inv_n = 1.0 / static_cast<double>(n);
        for (auto& x : a) x *= inv_n;
    }
}

struct SimParams {
    int nx = 256;
    int ny = 256;
    double lx = 40.0;
    double ly = 40.0;
    double alpha = 1.0;        // Parallel kinetic-electron coupling (adiabaticity)
    double kappa_d = 0.25;     // Magnetic curvature / interchange drive
    double kappa_n = 0.8;      // Fixed density gradient (local mode)
    double kappa_T = 1.5;      // Fixed ion temp gradient (local mode)
    double src_n = 0.0;        // Source amplitude for density (global mode)
    double src_T = 0.0;        // Source amplitude for ion temp (global mode)
    double D_n = 0.02;         // Diffusivity
    double D_T = 0.02;         // Thermal diffusivity
    double mu = 0.02;          // Viscosity
    double nu4 = 1.0e-4;       // Hyperviscosity / hyperdiffusion (grid-scale regularization)
    double dt = 0.01;
    double t_end = 100.0;
    double t_stat_start = 40.0;
    int diag_every = 20;
    bool global_mode = false;
    uint64_t seed = 12345;
    std::string label = "sim";
};

struct Diagnostics {
    double Q_mean = 0.0;
    double Q_std = 0.0;
    double Q_kurt = 0.0;
    double Q_skew = 0.0;
    double G_mean = 0.0;
    double G_std = 0.0;
    double G_kurt = 0.0;
    double kappa_n_eff = 0.0;
    double kappa_T_eff = 0.0;
    double turb_energy = 0.0;
    double zonal_energy = 0.0;
    double zonal_frac = 0.0;
    double staircase_index = 0.0; // std(dT/dx) / (|mean(dT/dx)| + eps)
    double spreading_ratio = 0.0; // turb intensity in outer buffer / core
    double avalanche_frac = 0.0;  // fraction of samples with Q > mean + 2*std
    double max_omega_E = 0.0;
    int n_samples = 0;
    bool blew_up = false;
    double t_final = 0.0;
    std::vector<double> prof_n;
    std::vector<double> prof_T;
    std::vector<double> prof_Q;
    std::vector<double> prof_G;
    std::vector<double> prof_I;
};

struct Solver {
    SimParams p;
    double dx, dy, inv_dx, inv_dy, inv_2dx, inv_2dy, inv_dx2, inv_dy2, inv_12dxdy;
    int nx, ny, ntot;
    std::vector<double> n, T, om, phi;
    std::vector<double> n_tmp, T_tmp, om_tmp;
    std::vector<double> dn1, dT1, dom1, dn2, dT2, dom2, dn3, dT3, dom3, dn4, dT4, dom4;
    std::vector<double> src_n_prof, src_T_prof, sponge_prof;
    std::vector<double> ky2_mod;
    std::vector<double> kx2_mod;
    std::vector<std::complex<double>> fft_buf_y;

    inline int idx(int i, int j) const {
        return i * ny + j;
    }

    explicit Solver(const SimParams& params) : p(params), nx(params.nx), ny(params.ny), ntot(params.nx * params.ny) {
        dx = p.lx / static_cast<double>(nx);
        dy = p.ly / static_cast<double>(ny);
        inv_dx = 1.0 / dx;
        inv_dy = 1.0 / dy;
        inv_2dx = 0.5 / dx;
        inv_2dy = 0.5 / dy;
        inv_dx2 = 1.0 / (dx * dx);
        inv_dy2 = 1.0 / (dy * dy);
        inv_12dxdy = 1.0 / (12.0 * dx * dy);

        n.assign(ntot, 0.0);
        T.assign(ntot, 0.0);
        om.assign(ntot, 0.0);
        phi.assign(ntot, 0.0);

        n_tmp.assign(ntot, 0.0);
        T_tmp.assign(ntot, 0.0);
        om_tmp.assign(ntot, 0.0);

        dn1.assign(ntot, 0.0); dT1.assign(ntot, 0.0); dom1.assign(ntot, 0.0);
        dn2.assign(ntot, 0.0); dT2.assign(ntot, 0.0); dom2.assign(ntot, 0.0);
        dn3.assign(ntot, 0.0); dT3.assign(ntot, 0.0); dom3.assign(ntot, 0.0);
        dn4.assign(ntot, 0.0); dT4.assign(ntot, 0.0); dom4.assign(ntot, 0.0);

        src_n_prof.assign(nx, 0.0);
        src_T_prof.assign(nx, 0.0);
        sponge_prof.assign(nx, 0.0);

        // Modified discrete wavenumbers matching 2nd-order centered Laplacian.
        ky2_mod.resize(ny);
        for (int k = 0; k < ny; ++k) {
            int m = (k <= ny / 2) ? k : (k - ny);
            double s = std::sin(PI * static_cast<double>(m) / static_cast<double>(ny));
            ky2_mod[k] = 4.0 * s * s * inv_dy2;
        }
        kx2_mod.resize(nx);
        for (int k = 0; k < nx; ++k) {
            int m = (k <= nx / 2) ? k : (k - nx);
            double s = std::sin(PI * static_cast<double>(m) / static_cast<double>(nx));
            kx2_mod[k] = 4.0 * s * s * inv_dx2;
        }

        // Source/sink profiles for global flux-driven mode.
        if (p.global_mode) {
            double x_src = 0.25 * p.lx;
            double w_src = 0.04 * p.lx;
            double x_sink_l = 0.04 * p.lx;
            double x_sink_r = 0.96 * p.lx;
            double w_sink = 0.05 * p.lx;
            for (int i = 0; i < nx; ++i) {
                double x = (i + 0.5) * dx;
                double gs = std::exp(-0.5 * std::pow((x - x_src) / w_src, 2));
                src_n_prof[i] = p.src_n * gs;
                src_T_prof[i] = p.src_T * gs;
                double gl = std::exp(-0.5 * std::pow(std::max(0.0, x_sink_l - x) / w_sink, 2));
                double gr = std::exp(-0.5 * std::pow(std::max(0.0, x - x_sink_r) / w_sink, 2));
                if (x < 0.08 * p.lx) sponge_prof[i] += 1.5 * std::pow((0.08 * p.lx - x) / (0.08 * p.lx), 2);
                if (x > 0.88 * p.lx) sponge_prof[i] += 2.0 * std::pow((x - 0.88 * p.lx) / (0.12 * p.lx), 2);
                (void)gl; (void)gr;
            }
        }

        // Initialize with small random broadband perturbation.
        std::mt19937_64 rng(p.seed);
        std::normal_distribution<double> nd(0.0, 1.0e-2);
        for (int i = 0; i < nx; ++i) {
            double env = 1.0;
            if (p.global_mode) {
                double x = (i + 0.5) * dx;
                env = std::sin(PI * x / p.lx);
                env = env * env;
            }
            for (int j = 0; j < ny; ++j) {
                n[idx(i, j)] = env * nd(rng);
                T[idx(i, j)] = env * nd(rng);
                om[idx(i, j)] = env * 0.5 * nd(rng);
            }
        }
        solve_poisson(om, phi);
    }

    // Solve grad^2 phi = omega.
    // Local mode: 2D FFT (periodic x, periodic y).
    // Global mode: 1D FFT in y + exact tridiagonal Thomas solver in x (Dirichlet phi=0 at boundaries).
    void solve_poisson(const std::vector<double>& rhs, std::vector<double>& sol) {
        std::vector<std::vector<std::complex<double>>> spec(nx, std::vector<std::complex<double>>(ny));

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < nx; ++i) {
            auto& row = spec[i];
            for (int j = 0; j < ny; ++j) {
                row[j] = std::complex<double>(rhs[idx(i, j)], 0.0);
            }
            fft1d(row, false);
        }

        if (!p.global_mode) {
            // FFT in x for each ky mode.
            #pragma omp parallel for schedule(static)
            for (int ky = 0; ky < ny; ++ky) {
                std::vector<std::complex<double>> col(nx);
                for (int i = 0; i < nx; ++i) col[i] = spec[i][ky];
                fft1d(col, false);
                double ky2 = ky2_mod[ky];
                for (int kx = 0; kx < nx; ++kx) {
                    double k2 = kx2_mod[kx] + ky2;
                    if (k2 > 1.0e-14) {
                        col[kx] /= (-k2);
                    } else {
                        col[kx] = 0.0;
                    }
                }
                fft1d(col, true);
                for (int i = 0; i < nx; ++i) spec[i][ky] = col[i];
            }
        } else {
            // Exact tridiagonal solve in x with Dirichlet BC (phi=0 at i=0 and i=nx-1).
            #pragma omp parallel for schedule(static)
            for (int ky = 0; ky < ny; ++ky) {
                double ky2 = ky2_mod[ky];
                int m = nx - 2; // interior points 1..nx-2
                double diag = -2.0 * inv_dx2 - ky2;
                double off = inv_dx2;
                std::vector<double> c_prime(m, 0.0);
                std::vector<std::complex<double>> d_prime(m, 0.0);

                double denom = diag;
                c_prime[0] = off / denom;
                d_prime[0] = spec[1][ky] / denom;
                for (int i = 1; i < m; ++i) {
                    denom = diag - off * c_prime[i - 1];
                    c_prime[i] = (i < m - 1) ? (off / denom) : 0.0;
                    d_prime[i] = (spec[i + 1][ky] - off * d_prime[i - 1]) / denom;
                }
                spec[0][ky] = 0.0;
                spec[nx - 1][ky] = 0.0;
                spec[nx - 2][ky] = d_prime[m - 1];
                for (int i = m - 2; i >= 0; --i) {
                    spec[i + 1][ky] = d_prime[i] - c_prime[i] * spec[i + 2][ky];
                }
            }
        }

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < nx; ++i) {
            auto& row = spec[i];
            fft1d(row, true);
            for (int j = 0; j < ny; ++j) {
                sol[idx(i, j)] = row[j].real();
            }
        }
    }

    inline int wrap_y(int j) const {
        if (j < 0) return j + ny;
        if (j >= ny) return j - ny;
        return j;
    }

    inline int map_x(int i) const {
        if (!p.global_mode) {
            if (i < 0) return i + nx;
            if (i >= nx) return i - nx;
            return i;
        }
        if (i < 0) return 0;
        if (i >= nx) return nx - 1;
        return i;
    }

    // Arakawa Jacobian {a, b} = da/dx db/dy - da/dy db/dx (energy and enstrophy conserving).
    inline double arakawa(const std::vector<double>& a, const std::vector<double>& b, int i, int j) const {
        int ip = map_x(i + 1);
        int im = map_x(i - 1);
        int jp = wrap_y(j + 1);
        int jm = wrap_y(j - 1);

        double a_ip_j  = a[idx(ip, j)];
        double a_im_j  = a[idx(im, j)];
        double a_i_jp  = a[idx(i, jp)];
        double a_i_jm  = a[idx(i, jm)];
        double a_ip_jp = a[idx(ip, jp)];
        double a_ip_jm = a[idx(ip, jm)];
        double a_im_jp = a[idx(im, jp)];
        double a_im_jm = a[idx(im, jm)];

        double b_ip_j  = b[idx(ip, j)];
        double b_im_j  = b[idx(im, j)];
        double b_i_jp  = b[idx(i, jp)];
        double b_i_jm  = b[idx(i, jm)];
        double b_ip_jp = b[idx(ip, jp)];
        double b_ip_jm = b[idx(ip, jm)];
        double b_im_jp = b[idx(im, jp)];
        double b_im_jm = b[idx(im, jm)];

        double jpp = (a_ip_j - a_im_j) * (b_i_jp - b_i_jm) - (a_i_jp - a_i_jm) * (b_ip_j - b_im_j);
        double jpx = a_ip_j * (b_ip_jp - b_ip_jm) - a_im_j * (b_im_jp - b_im_jm)
                   - a_i_jp * (b_ip_jp - b_im_jp) + a_i_jm * (b_ip_jm - b_im_jm);
        double jxp = a_ip_jp * (b_i_jp - b_ip_j) - a_im_jm * (b_im_j - b_i_jm)
                   - a_im_jp * (b_i_jp - b_im_j) + a_ip_jm * (b_ip_j - b_i_jm);

        return (jpp + jpx + jxp) * inv_12dxdy;
    }

    inline double lap(const std::vector<double>& f, int i, int j) const {
        int ip = map_x(i + 1), im = map_x(i - 1);
        int jp = wrap_y(j + 1), jm = wrap_y(j - 1);
        double c = f[idx(i, j)];
        return (f[idx(ip, j)] - 2.0 * c + f[idx(im, j)]) * inv_dx2
             + (f[idx(i, jp)] - 2.0 * c + f[idx(i, jm)]) * inv_dy2;
    }

    inline double biharm(const std::vector<double>& f, int i, int j) const {
        int ip = map_x(i + 1), im = map_x(i - 1);
        int jp = wrap_y(j + 1), jm = wrap_y(j - 1);
        return (lap(f, ip, j) - 2.0 * lap(f, i, j) + lap(f, im, j)) * inv_dx2
             + (lap(f, i, jp) - 2.0 * lap(f, i, j) + lap(f, i, jm)) * inv_dy2;
    }

    void compute_rhs(const std::vector<double>& fn,
                     const std::vector<double>& fT,
                     const std::vector<double>& fom,
                     const std::vector<double>& fphi,
                     std::vector<double>& rn,
                     std::vector<double>& rT,
                     std::vector<double>& rom) {
        const double inv_ny = 1.0 / static_cast<double>(ny);

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < nx; ++i) {
            // Zonal averages for modified Hasegawa-Wakatani non-adiabatic electron term.
            double n_bar = 0.0;
            double phi_bar = 0.0;
            for (int j = 0; j < ny; ++j) {
                int id = idx(i, j);
                n_bar += fn[id];
                phi_bar += fphi[id];
            }
            n_bar *= inv_ny;
            phi_bar *= inv_ny;

            double sn = p.global_mode ? src_n_prof[i] : 0.0;
            double sT = p.global_mode ? src_T_prof[i] : 0.0;
            double sp = p.global_mode ? sponge_prof[i] : 0.0;
            double kn = p.global_mode ? 0.0 : p.kappa_n;
            double kT = p.global_mode ? 0.0 : p.kappa_T;

            for (int j = 0; j < ny; ++j) {
                int id = idx(i, j);
                int jp = wrap_y(j + 1);
                int jm = wrap_y(j - 1);

                double dphi_dy = (fphi[idx(i, jp)] - fphi[idx(i, jm)]) * inv_2dy;
                double dn_dy   = (fn[idx(i, jp)]   - fn[idx(i, jm)])   * inv_2dy;
                double dT_dy   = (fT[idx(i, jp)]   - fT[idx(i, jm)])   * inv_2dy;

                double coup = p.alpha * ((fphi[id] - phi_bar) - (fn[id] - n_bar));

                double J_n  = arakawa(fphi, fn, i, j);
                double J_T  = arakawa(fphi, fT, i, j);
                double J_om = arakawa(fphi, fom, i, j);

                double lap_n  = lap(fn, i, j);
                double lap_T  = lap(fT, i, j);
                double lap_om = lap(fom, i, j);

                double bi_n  = biharm(fn, i, j);
                double bi_T  = biharm(fT, i, j);
                double bi_om = biharm(fom, i, j);

                rn[id] = -J_n - kn * dphi_dy + coup - p.kappa_d * (dphi_dy - dn_dy)
                       + p.D_n * lap_n - p.nu4 * bi_n + sn - sp * fn[id];

                rT[id] = -J_T - kT * dphi_dy - p.kappa_d * (dphi_dy - dT_dy)
                       + p.D_T * lap_T - p.nu4 * bi_T + sT - sp * fT[id];

                rom[id] = -J_om + coup - p.kappa_d * (dn_dy + dT_dy)
                        + p.mu * lap_om - p.nu4 * bi_om - sp * fom[id];
            }
        }
    }

    void step_rk4(double dt) {
        compute_rhs(n, T, om, phi, dn1, dT1, dom1);

        #pragma omp parallel for schedule(static)
        for (int k = 0; k < ntot; ++k) {
            n_tmp[k] = n[k] + 0.5 * dt * dn1[k];
            T_tmp[k] = T[k] + 0.5 * dt * dT1[k];
            om_tmp[k] = om[k] + 0.5 * dt * dom1[k];
        }
        solve_poisson(om_tmp, phi);
        compute_rhs(n_tmp, T_tmp, om_tmp, phi, dn2, dT2, dom2);

        #pragma omp parallel for schedule(static)
        for (int k = 0; k < ntot; ++k) {
            n_tmp[k] = n[k] + 0.5 * dt * dn2[k];
            T_tmp[k] = T[k] + 0.5 * dt * dT2[k];
            om_tmp[k] = om[k] + 0.5 * dt * dom2[k];
        }
        solve_poisson(om_tmp, phi);
        compute_rhs(n_tmp, T_tmp, om_tmp, phi, dn3, dT3, dom3);

        #pragma omp parallel for schedule(static)
        for (int k = 0; k < ntot; ++k) {
            n_tmp[k] = n[k] + dt * dn3[k];
            T_tmp[k] = T[k] + dt * dT3[k];
            om_tmp[k] = om[k] + dt * dom3[k];
        }
        solve_poisson(om_tmp, phi);
        compute_rhs(n_tmp, T_tmp, om_tmp, phi, dn4, dT4, dom4);

        const double c = dt / 6.0;
        #pragma omp parallel for schedule(static)
        for (int k = 0; k < ntot; ++k) {
            n[k]  += c * (dn1[k]  + 2.0 * dn2[k]  + 2.0 * dn3[k]  + dn4[k]);
            T[k]  += c * (dT1[k]  + 2.0 * dT2[k]  + 2.0 * dT3[k]  + dT4[k]);
            om[k] += c * (dom1[k] + 2.0 * dom2[k] + 2.0 * dom3[k] + dom4[k]);
        }
        solve_poisson(om, phi);
    }

    Diagnostics run() {
        Diagnostics diag;
        diag.prof_n.assign(nx, 0.0);
        diag.prof_T.assign(nx, 0.0);
        diag.prof_Q.assign(nx, 0.0);
        diag.prof_G.assign(nx, 0.0);
        diag.prof_I.assign(nx, 0.0);

        int i_lo = p.global_mode ? static_cast<int>(0.35 * nx) : 0;
        int i_hi = p.global_mode ? static_cast<int>(0.75 * nx) : nx;
        int i_buf_lo = static_cast<int>(0.78 * nx);
        int i_buf_hi = static_cast<int>(0.88 * nx);

        std::vector<double> Q_series, G_series;
        double sum_Eturb = 0.0, sum_Ezonal = 0.0, sum_max_wE = 0.0, sum_stair = 0.0, sum_spread = 0.0;
        int n_steps = static_cast<int>(std::round(p.t_end / p.dt));
        double t = 0.0;
        const double inv_ny = 1.0 / static_cast<double>(ny);

        for (int step = 1; step <= n_steps; ++step) {
            step_rk4(p.dt);
            t = step * p.dt;

            if (step % p.diag_every == 0) {
                // Check finiteness.
                if (!std::isfinite(phi[idx(nx / 2, ny / 2)]) || !std::isfinite(T[idx(nx / 2, ny / 2)]) ||
                    std::fabs(phi[idx(nx / 2, ny / 2)]) > 1.0e5) {
                    diag.blew_up = true;
                    diag.t_final = t;
                    break;
                }

                if (t >= p.t_stat_start) {
                    std::vector<double> nbar(nx, 0.0), Tbar(nx, 0.0), phibar(nx, 0.0);
                    std::vector<double> Qx(nx, 0.0), Gx(nx, 0.0), Ix(nx, 0.0);
                    double e_turb = 0.0, e_zonal = 0.0;

                    for (int i = 0; i < nx; ++i) {
                        double sn = 0.0, sT = 0.0, sp = 0.0;
                        for (int j = 0; j < ny; ++j) {
                            int id = idx(i, j);
                            sn += n[id]; sT += T[id]; sp += phi[id];
                        }
                        nbar[i] = sn * inv_ny;
                        Tbar[i] = sT * inv_ny;
                        phibar[i] = sp * inv_ny;

                        double q = 0.0, g = 0.0, it = 0.0;
                        for (int j = 0; j < ny; ++j) {
                            int id = idx(i, j);
                            int jp = wrap_y(j + 1), jm = wrap_y(j - 1);
                            double vx = -(phi[idx(i, jp)] - phi[idx(i, jm)]) * inv_2dy;
                            double nt = n[id] - nbar[i];
                            double Tt = T[id] - Tbar[i];
                            double pt = phi[id] - phibar[i];
                            q += Tt * vx;
                            g += nt * vx;
                            it += pt * pt + nt * nt;
                        }
                        Qx[i] = q * inv_ny;
                        Gx[i] = g * inv_ny;
                        Ix[i] = it * inv_ny;

                        diag.prof_n[i] += nbar[i];
                        diag.prof_T[i] += Tbar[i];
                        diag.prof_Q[i] += Qx[i];
                        diag.prof_G[i] += Gx[i];
                        diag.prof_I[i] += Ix[i];
                    }

                    double q_core = 0.0, g_core = 0.0, I_core = 0.0, I_buf = 0.0;
                    int cnt_core = std::max(1, i_hi - i_lo);
                    int cnt_buf = std::max(1, i_buf_hi - i_buf_lo);
                    for (int i = i_lo; i < i_hi; ++i) {
                        q_core += Qx[i];
                        g_core += Gx[i];
                        I_core += Ix[i];
                        int ip = map_x(i + 1), im = map_x(i - 1);
                        double vy_z = (phibar[ip] - phibar[im]) * inv_2dx;
                        e_zonal += 0.5 * vy_z * vy_z;
                        double e_loc = 0.0;
                        for (int j = 0; j < ny; ++j) {
                            double dpx = (phi[idx(ip, j)] - phi[idx(im, j)]) * inv_2dx - vy_z;
                            double dpy = (phi[idx(i, wrap_y(j + 1))] - phi[idx(i, wrap_y(j - 1))]) * inv_2dy;
                            e_loc += 0.5 * (dpx * dpx + dpy * dpy);
                        }
                        e_turb += e_loc * inv_ny;
                    }
                    q_core /= cnt_core;
                    g_core /= cnt_core;
                    I_core /= cnt_core;
                    for (int i = i_buf_lo; i < i_buf_hi; ++i) I_buf += Ix[i];
                    I_buf /= cnt_buf;

                    // Staircase corrugation and max E x B shearing rate in core.
                    double max_wE = 0.0, dT_sum = 0.0, dT2_sum = 0.0;
                    for (int i = i_lo + 1; i < i_hi - 1; ++i) {
                        double wE = std::fabs((phibar[i + 1] - 2.0 * phibar[i] + phibar[i - 1]) * inv_dx2);
                        if (wE > max_wE) max_wE = wE;
                        double dTdx = (Tbar[i + 1] - Tbar[i - 1]) * inv_2dx;
                        dT_sum += dTdx;
                        dT2_sum += dTdx * dTdx;
                    }
                    int nc = std::max(1, i_hi - i_lo - 2);
                    double dT_m = dT_sum / nc;
                    double dT_var = std::max(0.0, dT2_sum / nc - dT_m * dT_m);
                    sum_stair += std::sqrt(dT_var) / (std::fabs(dT_m) + 1.0e-4);
                    sum_max_wE += max_wE;
                    sum_spread += I_buf / (I_core + 1.0e-12);
                    sum_Eturb += e_turb / cnt_core;
                    sum_Ezonal += e_zonal / cnt_core;

                    Q_series.push_back(q_core);
                    G_series.push_back(g_core);
                    diag.n_samples++;
                }
            }
        }
        diag.t_final = t;

        if (diag.n_samples > 0) {
            double inv_s = 1.0 / static_cast<double>(diag.n_samples);
            for (int i = 0; i < nx; ++i) {
                diag.prof_n[i] *= inv_s;
                diag.prof_T[i] *= inv_s;
                diag.prof_Q[i] *= inv_s;
                diag.prof_G[i] *= inv_s;
                diag.prof_I[i] *= inv_s;
            }
            auto stats = [](const std::vector<double>& v, double& mean, double& sd, double& skew, double& kurt, double& aval) {
                mean = 0.0;
                for (double x : v) mean += x;
                mean /= v.size();
                double m2 = 0.0, m3 = 0.0, m4 = 0.0;
                for (double x : v) {
                    double d = x - mean;
                    m2 += d * d; m3 += d * d * d; m4 += d * d * d * d;
                }
                m2 /= v.size(); m3 /= v.size(); m4 /= v.size();
                sd = std::sqrt(m2);
                if (sd > 1.0e-14) {
                    skew = m3 / (sd * sd * sd);
                    kurt = m4 / (m2 * m2);
                } else {
                    skew = 0.0; kurt = 3.0;
                }
                int cnt = 0;
                for (double x : v) if (x > mean + 2.0 * sd) ++cnt;
                aval = static_cast<double>(cnt) / static_cast<double>(v.size());
            };
            double g_skew = 0.0, g_aval = 0.0;
            stats(Q_series, diag.Q_mean, diag.Q_std, diag.Q_skew, diag.Q_kurt, diag.avalanche_frac);
            stats(G_series, diag.G_mean, diag.G_std, g_skew, diag.G_kurt, g_aval);

            diag.turb_energy = sum_Eturb * inv_s;
            diag.zonal_energy = sum_Ezonal * inv_s;
            diag.zonal_frac = diag.zonal_energy / (diag.zonal_energy + diag.turb_energy + 1.0e-15);
            diag.staircase_index = sum_stair * inv_s;
            diag.max_omega_E = sum_max_wE * inv_s;
            diag.spreading_ratio = sum_spread * inv_s;

            if (p.global_mode) {
                // Linear regression of mean profiles over core window for emergent effective gradients.
                double sx = 0.0, sxx = 0.0, sn = 0.0, sxn = 0.0, sT = 0.0, sxT = 0.0;
                int cnt = i_hi - i_lo;
                for (int i = i_lo; i < i_hi; ++i) {
                    double x = (i + 0.5) * dx;
                    sx += x; sxx += x * x;
                    sn += diag.prof_n[i]; sxn += x * diag.prof_n[i];
                    sT += diag.prof_T[i]; sxT += x * diag.prof_T[i];
                }
                double denom = cnt * sxx - sx * sx;
                if (std::fabs(denom) > 1.0e-14) {
                    diag.kappa_n_eff = -((cnt * sxn - sx * sn) / denom);
                    diag.kappa_T_eff = -((cnt * sxT - sx * sT) / denom);
                }
            } else {
                diag.kappa_n_eff = p.kappa_n;
                diag.kappa_T_eff = p.kappa_T;
            }
        }
        return diag;
    }
};

static void write_diag_json(std::ostream& os, const SimParams& p, const Diagnostics& d) {
    os << std::setprecision(8);
    os << "{";
    os << "\"label\":\"" << p.label << "\",";
    os << "\"global_mode\":" << (p.global_mode ? "true" : "false") << ",";
    os << "\"nx\":" << p.nx << ",\"ny\":" << p.ny << ",";
    os << "\"lx\":" << p.lx << ",\"ly\":" << p.ly << ",";
    os << "\"alpha\":" << p.alpha << ",\"kappa_d\":" << p.kappa_d << ",";
    os << "\"src_n\":" << p.src_n << ",\"src_T\":" << p.src_T << ",";
    os << "\"kappa_n_in\":" << p.kappa_n << ",\"kappa_T_in\":" << p.kappa_T << ",";
    os << "\"kappa_n_eff\":" << d.kappa_n_eff << ",\"kappa_T_eff\":" << d.kappa_T_eff << ",";
    os << "\"dt\":" << p.dt << ",\"t_end\":" << p.t_end << ",\"t_final\":" << d.t_final << ",";
    os << "\"seed\":" << p.seed << ",\"blew_up\":" << (d.blew_up ? "true" : "false") << ",";
    os << "\"n_samples\":" << d.n_samples << ",";
    os << "\"Q_mean\":" << d.Q_mean << ",\"Q_std\":" << d.Q_std << ",\"Q_skew\":" << d.Q_skew << ",\"Q_kurt\":" << d.Q_kurt << ",";
    os << "\"G_mean\":" << d.G_mean << ",\"G_std\":" << d.G_std << ",\"G_kurt\":" << d.G_kurt << ",";
    os << "\"turb_energy\":" << d.turb_energy << ",\"zonal_energy\":" << d.zonal_energy << ",\"zonal_frac\":" << d.zonal_frac << ",";
    os << "\"staircase_index\":" << d.staircase_index << ",\"spreading_ratio\":" << d.spreading_ratio << ",";
    os << "\"avalanche_frac\":" << d.avalanche_frac << ",\"max_omega_E\":" << d.max_omega_E;
    os << "}";
}

int main(int argc, char** argv) {
    int task_id = 0;
    bool smoke = false;
    std::string out_path = "results_0.json";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--task-id" && i + 1 < argc) task_id = std::stoi(argv[++i]);
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (arg == "--smoke") smoke = true;
    }

    // 16-task production parameter matrix:
    // alpha in {0.2, 0.5, 1.0, 2.0} (kinetic-electron non-adiabaticity scan)
    // src   in {0.015, 0.04, 0.09, 0.18} (near-marginal-threshold to strongly driven flux scan)
    const double alphas[4] = {0.2, 0.5, 1.0, 2.0};
    const double srcs[4]   = {0.015, 0.04, 0.09, 0.18};

    int ia = (task_id / 4) % 4;
    int is = task_id % 4;
    double alpha = alphas[ia];
    double src = srcs[is];
    double kappa_d = 0.20 + 0.05 * (task_id % 2); // 0.20 or 0.25 curvature drive

    int nx_g = smoke ? 64  : 512;
    int ny_g = smoke ? 64  : 256;
    int nx_l = smoke ? 64  : 256;
    int ny_l = smoke ? 64  : 256;
    double lx_g = smoke ? 20.0 : 80.0;
    double lx_l = smoke ? 20.0 : 40.0;
    double ly   = smoke ? 20.0 : 40.0;
    double dt   = smoke ? 0.02 : 0.008;
    double t_end_g = smoke ? 0.4 : 400.0;
    double t_stat_g = smoke ? 0.2 : 160.0;
    double t_end_l = smoke ? 0.4 : 280.0;
    double t_stat_l = smoke ? 0.2 : 100.0;
    int diag_every = smoke ? 5 : 25;
    int n_seeds = smoke ? 1 : 2;

    std::vector<std::pair<SimParams, Diagnostics>> records;
    double t0 = omp_get_wtime();

    // 1. Run global flux-driven ensemble at this (alpha, src, kappa_d).
    double kn_eff_avg = 0.0, kT_eff_avg = 0.0;
    double Qg_avg = 0.0, Gg_avg = 0.0;
    int g_ok = 0;

    for (int s = 0; s < n_seeds; ++s) {
        SimParams pg;
        pg.nx = nx_g; pg.ny = ny_g; pg.lx = lx_g; pg.ly = ly;
        pg.alpha = alpha; pg.kappa_d = kappa_d;
        pg.kappa_n = 0.0; pg.kappa_T = 0.0;
        pg.src_n = 0.5 * src; pg.src_T = src;
        pg.D_n = 0.025; pg.D_T = 0.025; pg.mu = 0.025; pg.nu4 = 5.0e-5;
        pg.dt = dt; pg.t_end = t_end_g; pg.t_stat_start = t_stat_g;
        pg.diag_every = diag_every;
        pg.global_mode = true;
        pg.seed = 3152000ULL + task_id * 100ULL + s;
        pg.label = "global_s" + std::to_string(s);

        Solver solver(pg);
        Diagnostics d = solver.run();
        if (!d.blew_up && d.n_samples > 0) {
            kn_eff_avg += d.kappa_n_eff;
            kT_eff_avg += d.kappa_T_eff;
            Qg_avg += d.Q_mean;
            Gg_avg += d.G_mean;
            g_ok++;
        }
        records.emplace_back(pg, d);
    }

    if (g_ok > 0) {
        kn_eff_avg /= g_ok;
        kT_eff_avg /= g_ok;
        Qg_avg /= g_ok;
        Gg_avg /= g_ok;
    } else {
        kn_eff_avg = 0.4;
        kT_eff_avg = 0.8;
    }

    // Clamp matched gradients to a physically sensible positive bracket if emergent profile is noisy.
    double kn_base = std::max(0.05, std::fabs(kn_eff_avg));
    double kT_base = std::max(0.10, std::fabs(kT_eff_avg));

    // 2. Run matched local fixed-gradient scan around (kn_base, kT_base) to extract local flux and stiffness.
    const double mults_smoke[2] = {0.8, 1.2};
    const double mults_prod[5]  = {0.5, 0.8, 1.0, 1.25, 1.6};
    const int n_mult = smoke ? 2 : 5;
    const double* mults = smoke ? mults_smoke : mults_prod;

    double Ql_matched = 0.0, Gl_matched = 0.0;
    for (int im = 0; im < n_mult; ++im) {
        double m = mults[im];
        for (int s = 0; s < n_seeds; ++s) {
            SimParams pl;
            pl.nx = nx_l; pl.ny = ny_l; pl.lx = lx_l; pl.ly = ly;
            pl.alpha = alpha; pl.kappa_d = kappa_d;
            pl.kappa_n = m * kn_base;
            pl.kappa_T = m * kT_base;
            pl.D_n = 0.025; pl.D_T = 0.025; pl.mu = 0.025; pl.nu4 = 5.0e-5;
            pl.dt = dt; pl.t_end = t_end_l; pl.t_stat_start = t_stat_l;
            pl.diag_every = diag_every;
            pl.global_mode = false;
            pl.seed = 3152500ULL + task_id * 1000ULL + im * 10ULL + s;
            pl.label = "local_m" + std::to_string(im) + "_s" + std::to_string(s);

            Solver solver(pl);
            Diagnostics d = solver.run();
            if (std::fabs(m - 1.0) < 1.0e-6 && !d.blew_up && d.n_samples > 0) {
                Ql_matched += d.Q_mean;
                Gl_matched += d.G_mean;
            }
            records.emplace_back(pl, d);
        }
    }
    if (n_seeds > 0) {
        Ql_matched /= n_seeds;
        Gl_matched /= n_seeds;
    }

    double elapsed = omp_get_wtime() - t0;

    std::ofstream ofs(out_path);
    if (!ofs) {
        std::cerr << "Failed to open output file: " << out_path << "\n";
        return 1;
    }
    ofs << std::setprecision(8);
    ofs << "{\n";
    ofs << "  \"problem\": \"PC-003152\",\n";
    ofs << "  \"task_id\": " << task_id << ",\n";
    ofs << "  \"smoke\": " << (smoke ? "true" : "false") << ",\n";
    ofs << "  \"omp_threads\": " << omp_get_max_threads() << ",\n";
    ofs << "  \"elapsed_sec\": " << elapsed << ",\n";
    ofs << "  \"params\": {\"alpha\": " << alpha << ", \"src_T\": " << src << ", \"src_n\": " << 0.5 * src << ", \"kappa_d\": " << kappa_d << "},\n";
    ofs << "  \"summary\": {\n";
    ofs << "    \"kappa_n_eff_global\": " << kn_eff_avg << ",\n";
    ofs << "    \"kappa_T_eff_global\": " << kT_eff_avg << ",\n";
    ofs << "    \"Q_global_mean\": " << Qg_avg << ",\n";
    ofs << "    \"G_global_mean\": " << Gg_avg << ",\n";
    ofs << "    \"Q_local_matched\": " << Ql_matched << ",\n";
    ofs << "    \"G_local_matched\": " << Gl_matched << ",\n";
    ofs << "    \"flux_ratio_Q\": " << (std::fabs(Ql_matched) > 1.0e-12 ? Qg_avg / Ql_matched : 0.0) << ",\n";
    ofs << "    \"flux_ratio_G\": " << (std::fabs(Gl_matched) > 1.0e-12 ? Gg_avg / Gl_matched : 0.0) << "\n";
    ofs << "  },\n";
    ofs << "  \"runs\": [\n";
    for (size_t i = 0; i < records.size(); ++i) {
        ofs << "    ";
        write_diag_json(ofs, records[i].first, records[i].second);
        if (i + 1 < records.size()) ofs << ",";
        ofs << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    ofs.close();

    std::cout << "PC-003152 task " << task_id << " finished in " << elapsed
              << " s, runs=" << records.size() << ", out=" << out_path << "\n";
    return 0;
}
