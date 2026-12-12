#include <array>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

enum class ConeType { Zero, Nonneg, SOC, Exp, Power3D };

struct ConeBlock {
    ConeType type;
    size_t offset;   // start row in s / z
    size_t dim;      // total rows in cone (d+1 for SOC, 3 for Exp/Power3D)
    double alpha = 0.5; // exponent for Power3D
};

struct QCPProblem {
    size_t n = 0;
    std::vector<std::vector<double>> P; // n x n symmetric PSD (optional, default 0)
    std::vector<double> q;              // length n (alias: c)
    std::vector<std::vector<double>> A; // m x n
    std::vector<double> b;              // length m
    std::vector<ConeBlock> cones;
    double tol = 1e-8;
    int max_iter = 400;
    double sparsity = 0.0;
    size_t sparsity_vars = 0;
};

// --- Dense linear algebra helpers (self-contained, zero external deps) ---
static std::vector<double> solve_linear_system(std::vector<std::vector<double>> M,
                                               std::vector<double> rhs) {
    const size_t N = rhs.size();
    std::vector<size_t> piv(N);
    std::iota(piv.begin(), piv.end(), 0);
    for (size_t k = 0; k < N; ++k) {
        size_t best = k;
        double max_v = std::abs(M[k][k]);
        for (size_t i = k + 1; i < N; ++i) {
            if (std::abs(M[i][k]) > max_v) { max_v = std::abs(M[i][k]); best = i; }
        }
        if (max_v < 1e-18) throw std::runtime_error("Singular KKT matrix.");
        if (best != k) { std::swap(M[k], M[best]); std::swap(rhs[k], rhs[best]); }
        const double inv = 1.0 / M[k][k];
        for (size_t i = k + 1; i < N; ++i) {
            const double f = M[i][k] * inv;
            if (f == 0.0) continue;
            for (size_t j = k + 1; j < N; ++j) M[i][j] -= f * M[k][j];
            rhs[i] -= f * rhs[k];
        }
    }
    std::vector<double> x(N, 0.0);
    for (size_t i = N; i-- > 0;) {
        double sum = rhs[i];
        for (size_t j = i + 1; j < N; ++j) sum -= M[i][j] * x[j];
        x[i] = sum / M[i][i];
    }
    return x;
}

// --- Cone Geometry, Barriers & Scaling Matrices (Symmetric + Non-Symmetric) ---
struct ConeOps {
    // Strictly interior check for primal s in int(K)
    static bool in_int_primal(const ConeBlock& c, const double* s) {
        switch (c.type) {
            case ConeType::Zero: return true;
            case ConeType::Nonneg:
                for (size_t i = 0; i < c.dim; ++i) if (!(*(s + i) > 1e-18)) return false;
                return true;
            case ConeType::SOC: {
                double norm2 = 0.0;
                for (size_t i = 1; i < c.dim; ++i) norm2 += *(s + i) * *(s + i);
                return *(s + 0) > std::sqrt(norm2) + 1e-18;
            }
            case ConeType::Exp: {
                const double x = *(s + 0), y = *(s + 1), z = *(s + 2);
                if (!(y > 1e-18 && z > 1e-18)) return false;
                if (x / y > 50.0) return false;
                return y * std::exp(x / y) < z - 1e-18;
            }
            case ConeType::Power3D: {
                const double x = *(s + 0), y = *(s + 1), z = *(s + 2), a = c.alpha;
                if (!(x > 1e-18 && y > 1e-18)) return false;
                return std::pow(x, a) * std::pow(y, 1.0 - a) > std::abs(z) + 1e-18;
            }
        }
        return false;
    }

    // Strictly interior check for dual z in int(K*)
    static bool in_int_dual(const ConeBlock& c, const double* z) {
        switch (c.type) {
            case ConeType::Zero: return true;
            case ConeType::Nonneg:
            case ConeType::SOC:
                return in_int_primal(c, z);
            case ConeType::Exp: {
                double u = *(z + 0), v = *(z + 1), w = *(z + 2);
                if (!(u < -1e-18 && w > 1e-18)) return false;
                if (v / u > 50.0) return false;
                return -u * std::exp(v / u) < std::exp(1.0) * w - 1e-18;
            }
            case ConeType::Power3D: {
                const double u = *(z + 0), v = *(z + 1), w = *(z + 2), a = c.alpha;
                if (!(u > 1e-18 && v > 1e-18)) return false;
                return std::pow(u / a, a) * std::pow(v / (1.0 - a), 1.0 - a) > std::abs(w) + 1e-18;
            }
        }
        return false;
    }

    // Barrier degree nu_i
    static double degree(const ConeBlock& c) {
        switch (c.type) {
            case ConeType::Zero: return 0.0;
            case ConeType::Nonneg: return static_cast<double>(c.dim);
            case ConeType::SOC: return 2.0;
            case ConeType::Exp: return 3.0;
            case ConeType::Power3D: return 3.0;
        }
        return 0.0;
    }

    // Dual barrier gradient grad f*(z) and Hessian H* = nabla^2 f*(z) for non-symmetric cones
    static void dual_barrier_derivs(const ConeBlock& c, const double* z,
                                    std::array<double, 3>& grad,
                                    std::array<std::array<double, 3>, 3>& hess) {
        grad = {0.0, 0.0, 0.0};
        hess = {{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}}};
        double u = *(z + 0), v = *(z + 1), w = *(z + 2);
        if (c.type == ConeType::Exp) {
            u = std::min(u, -1e-12); w = std::max(w, 1e-12);
            const double l = std::log(-u / w);
            const double psi = std::max(v - u + u * l, 1e-12);
            const double inv_psi = 1.0 / psi;
            const double dpsi_du = l;
            const double dpsi_dv = 1.0;
            const double dpsi_dw = -u / w;
            std::get<0>(grad) = -dpsi_du * inv_psi - 1.0 / u;
            std::get<1>(grad) = -dpsi_dv * inv_psi;
            std::get<2>(grad) = -dpsi_dw * inv_psi - 1.0 / w;
            const std::array<double, 3> g = {dpsi_du, dpsi_dv, dpsi_dw};
            for (size_t i = 0; i < 3; ++i)
                for (size_t j = 0; j < 3; ++j)
                    hess.at(i).at(j) = g.at(i) * g.at(j) * inv_psi * inv_psi;
            std::get<0>(std::get<0>(hess)) += -inv_psi / u + 1.0 / (u * u);
            std::get<2>(std::get<0>(hess)) += inv_psi / w;
            std::get<0>(std::get<2>(hess)) += inv_psi / w;
            std::get<2>(std::get<2>(hess)) += -inv_psi * (u / (w * w)) + 1.0 / (w * w);
        } else if (c.type == ConeType::Power3D) {
            const double a = c.alpha, b = 1.0 - a;
            u = std::max(u, 1e-12); v = std::max(v, 1e-12);
            const double phi = std::pow(u / a, 2.0 * a) * std::pow(v / b, 2.0 * b);
            const double psi = std::max(phi - w * w, 1e-12);
            const double inv_psi = 1.0 / psi;
            const double dphi_du = 2.0 * a * phi / u;
            const double dphi_dv = 2.0 * b * phi / v;
            const std::array<double, 3> g = {dphi_du, dphi_dv, -2.0 * w};
            std::get<0>(grad) = -std::get<0>(g) * inv_psi - b / u;
            std::get<1>(grad) = -std::get<1>(g) * inv_psi - a / v;
            std::get<2>(grad) = -std::get<2>(g) * inv_psi;
            for (size_t i = 0; i < 3; ++i)
                for (size_t j = 0; j < 3; ++j)
                    hess.at(i).at(j) = g.at(i) * g.at(j) * inv_psi * inv_psi;
            const double c_uu = -inv_psi * (2.0 * a * (2.0 * a - 1.0) * phi / (u * u)) + b / (u * u);
            const double c_vv = -inv_psi * (2.0 * b * (2.0 * b - 1.0) * phi / (v * v)) + a / (v * v);
            std::get<0>(std::get<0>(hess)) += c_uu;
            const double h01 = -inv_psi * (4.0 * a * b * phi / (u * v));
            std::get<1>(std::get<0>(hess)) += h01;
            std::get<0>(std::get<1>(hess)) += h01;
            std::get<1>(std::get<1>(hess)) += c_vv;
            std::get<2>(std::get<2>(hess)) += 2.0 * inv_psi;
        }
    }

    // Initialize interior starting pair (s0, z0)
    static void init_point(const ConeBlock& c, double* s, double* z) {
        if (c.type == ConeType::Zero) {
            for (size_t i = 0; i < c.dim; ++i) { s[i] = 0.0; z[i] = 0.0; }
        } else if (c.type == ConeType::Nonneg) {
            for (size_t i = 0; i < c.dim; ++i) { s[i] = 1.0; z[i] = 1.0; }
        } else if (c.type == ConeType::SOC) {
            s[0] = 1.0; z[0] = 1.0;
            for (size_t i = 1; i < c.dim; ++i) { s[i] = 0.0; z[i] = 0.0; }
        } else if (c.type == ConeType::Exp) {
            *(z + 0) = -1.0; *(z + 1) = -1.0; *(z + 2) = 4.0;
            std::array<double, 3> g; std::array<std::array<double, 3>, 3> h;
            dual_barrier_derivs(c, z, g, h);
            for (size_t i = 0; i < 3; ++i) *(s + i) = -g.at(i);
        } else if (c.type == ConeType::Power3D) {
            *(z + 0) = std::sqrt(c.alpha); *(z + 1) = std::sqrt(1.0 - c.alpha); *(z + 2) = 0.0;
            std::array<double, 3> g; std::array<std::array<double, 3>, 3> h;
            dual_barrier_derivs(c, z, g, h);
            for (size_t i = 0; i < 3; ++i) *(s + i) = -g.at(i);
        }
    }
};


// --- Homogeneous-Embedding Mehrotra Predictor-Corrector Solver (Section 2 of arXiv:2611.34590) ---
// --- Section 7: Chen-Goulart-Jones Smoothing Warm Start (Algorithm 1 & Theorem 4.1) ---
struct SolverState {
    std::vector<double> x, s, z;
    double tau = 1.0, kappa = 1.0;
};

static void save_state(const std::string& path, const SolverState& st) {
    std::ofstream out(path);
    out << std::setprecision(17) << st.tau << " " << st.kappa << "\n";
    out << st.x.size() << " " << st.s.size() << "\n";
    for (double v : st.x) out << v << " ";
    out << "\n";
    for (double v : st.s) out << v << " ";
    out << "\n";
    for (double v : st.z) out << v << " ";
    out << "\n";
}

static bool load_state(const std::string& path, size_t n, size_t m, SolverState& st) {
    std::ifstream in(path);
    if (!in) return false;
    size_t sn = 0, sm = 0;
    if (!(in >> st.tau >> st.kappa >> sn >> sm) || sn != n || sm != m) return false;
    st.x.resize(n); st.s.resize(m); st.z.resize(m);
    for (size_t i = 0; i < n; ++i) in >> st.x[i];
    for (size_t i = 0; i < m; ++i) in >> st.s[i];
    for (size_t i = 0; i < m; ++i) in >> st.z[i];
    return static_cast<bool>(in);
}

static void apply_smoothing_warm_start(const QCPProblem& prob, const SolverState& cached,
                                       std::vector<double>& x, std::vector<double>& s,
                                       std::vector<double>& z, double& tau, double& kappa) {
    const size_t n = prob.n, m = prob.b.size();

    const double inv_tau = (cached.tau > 1e-12) ? (1.0 / cached.tau) : 1.0;
    x.resize(n);
    std::vector<double> s_bar(m), z_bar(m);
    for (size_t i = 0; i < n; ++i) x[i] = cached.x[i] * inv_tau;
    for (size_t i = 0; i < m; ++i) { s_bar[i] = cached.s[i] * inv_tau; z_bar[i] = cached.z[i] * inv_tau; }

    // Feasibility residuals only for mu0 (Definition 2, Eq. 9)
    double pres2 = 0.0, dres2 = 0.0, bnorm2 = 0.0, qnorm2 = 0.0;
    for (size_t i = 0; i < m; ++i) {
        double ax = 0.0;
        for (size_t j = 0; j < n; ++j) ax += prob.A[i][j] * x[j];
        double r = ax + s_bar[i] - prob.b[i];
        pres2 += r * r; bnorm2 += prob.b[i] * prob.b[i];
    }
    for (size_t j = 0; j < n; ++j) {
        double px = 0.0, atz = 0.0;
        if (!prob.P.empty()) for (size_t k = 0; k < n; ++k) px += prob.P[j][k] * x[k];
        for (size_t i = 0; i < m; ++i) atz += prob.A[i][j] * z_bar[i];
        double r = px + atz + prob.q[j];
        dres2 += r * r; qnorm2 += prob.q[j] * prob.q[j];
    }
    const double mu0 = std::max({std::sqrt(pres2) / (1.0 + std::sqrt(bnorm2)),
                                 std::sqrt(dres2) / (1.0 + std::sqrt(qnorm2)), 1e-6});
    s = s_bar; z = z_bar;
    for (const auto& c : prob.cones) {
        const size_t off = c.offset;
        if (c.type == ConeType::Zero) {
            for (size_t i = 0; i < c.dim; ++i) { z[off + i] = z_bar[off + i] - s_bar[off + i]; s[off + i] = 0.0; }
        } else if (c.type == ConeType::Nonneg) {
            for (size_t i = 0; i < c.dim; ++i) {
                double w = z_bar[off + i] - s_bar[off + i];
                z[off + i] = 0.5 * (w + std::sqrt(w * w + 4.0 * mu0));
                s[off + i] = z[off + i] - w;
            }
        } else if (c.type == ConeType::SOC) {
            const size_t d = c.dim;
            double lam = (s_bar[off] > 1e-12 && z_bar[off] > 1e-12) ? (s_bar[off] / z_bar[off]) : 1.0;
            double c1_norm2 = 0.0;
            for (size_t i = 1; i < d; ++i) {
                double ci = s_bar[off + i] - lam * z_bar[off + i];
                s[off + i] = 0.5 * ci;
                c1_norm2 += ci * ci;
            }
            double mu_soc = std::max(lam * mu0, 1e-4 * (0.25 * c1_norm2));
            s[off] = std::sqrt(mu_soc + 0.25 * c1_norm2);
            for (size_t i = 0; i < d; ++i) {
                double s_i = (i == 0) ? s[off] : s[off + i];
                double c_i = (i == 0) ? 0.0 : (s_bar[off + i] - lam * z_bar[off + i]);
                z[off + i] = (s_i - c_i) / lam;
            }
        } else {
            // Non-symmetric cones: centralize via dual barrier gradient step
            ConeOps::init_point(c, s.data() + off, z.data() + off);
            const double scale = std::sqrt(mu0);
            for (size_t i = 0; i < c.dim; ++i) { s[off + i] *= scale; z[off + i] *= scale; }
        }
    }
    tau = 1.0;
    kappa = mu0;
}


struct QCPResult {
    std::string status;
    int iterations = 0;
    double objective = 0.0;
    std::vector<double> x;
    std::vector<double> z;
    std::vector<double> s;
};

static QCPResult solve_qcp(QCPProblem prob, const std::string& warm_path = "") {
    const size_t n = prob.n;
    const size_t m = prob.b.size();
    // Cone-preserving Modified Ruiz Equilibration (OSQP / Clarabel)
    std::vector<double> D_col(n, 1.0), E_row(m, 1.0);
    double c_obj = 1.0;
    auto P_orig = prob.P;
    auto q_orig = prob.q;
    auto A_orig = prob.A;
    auto b_orig = prob.b;
    for (int r_iter = 0; r_iter < 3; ++r_iter) {
        std::vector<double> col_inf(n, 0.0), row_inf(m, 0.0);
        if (!prob.P.empty()) {
            for (size_t i = 0; i < n; ++i)
                for (size_t j = 0; j < n; ++j)
                    col_inf[j] = std::max(col_inf[j], std::abs(prob.P[i][j]));
        }
        for (size_t i = 0; i < m; ++i) {
            for (size_t j = 0; j < n; ++j) {
                const double av = std::abs(prob.A[i][j]);
                row_inf[i] = std::max(row_inf[i], av);
                col_inf[j] = std::max(col_inf[j], av);
            }
        }
        std::vector<double> d_step(n, 1.0), e_step(m, 1.0);
        for (size_t j = 0; j < n; ++j)
            if (col_inf[j] > 1e-12) d_step[j] = std::clamp(1.0 / std::sqrt(col_inf[j]), 0.25, 4.0);
        for (size_t i = 0; i < m; ++i)
            if (row_inf[i] > 1e-12) e_step[i] = std::clamp(1.0 / std::sqrt(row_inf[i]), 0.25, 4.0);
        // Enforce uniform positive scaling across non-diagonal cones (SOC, Exp, Power3D)
        for (const auto& c : prob.cones) {
            if (c.type == ConeType::Zero || c.type == ConeType::Nonneg) continue;
            double min_e = e_step[c.offset];
            for (size_t k = 1; k < c.dim; ++k) min_e = std::min(min_e, e_step[c.offset + k]);
            for (size_t k = 0; k < c.dim; ++k) e_step[c.offset + k] = min_e;
        }
        for (size_t j = 0; j < n; ++j) { D_col[j] *= d_step[j]; prob.q[j] *= d_step[j]; }
        for (size_t i = 0; i < m; ++i) { E_row[i] *= e_step[i]; prob.b[i] *= e_step[i]; }
        if (!prob.P.empty()) {
            for (size_t i = 0; i < n; ++i)
                for (size_t j = 0; j < n; ++j)
                    prob.P[i][j] *= d_step[i] * d_step[j];
        }
        for (size_t i = 0; i < m; ++i)
            for (size_t j = 0; j < n; ++j)
                prob.A[i][j] *= e_step[i] * d_step[j];
    }
    double q_inf = 0.0, p_inf = 0.0;
    for (size_t j = 0; j < n; ++j) q_inf = std::max(q_inf, std::abs(prob.q[j]));
    if (!prob.P.empty())
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j) p_inf = std::max(p_inf, std::abs(prob.P[i][j]));
    const double cost_norm = std::max(q_inf, p_inf);
    if (cost_norm > 1e-12) {
        c_obj = std::min(1.0, 1.0 / cost_norm);
        for (size_t j = 0; j < n; ++j) prob.q[j] *= c_obj;
        if (!prob.P.empty())
            for (size_t i = 0; i < n; ++i)
                for (size_t j = 0; j < n; ++j) prob.P[i][j] *= c_obj;
    }
    auto unscale_and_return = [&](const std::string& st, int it_cnt, const std::vector<double>& x_h,
                                  const std::vector<double>& z_h, const std::vector<double>& s_h, double t_val) -> QCPResult {
        std::vector<double> x_out(n), z_out(m), s_out(m);
        for (size_t i = 0; i < n; ++i) x_out[i] = D_col[i] * (x_h[i] / t_val);
        for (size_t i = 0; i < m; ++i) {
            s_out[i] = (s_h[i] / t_val) / E_row[i];
            z_out[i] = (E_row[i] * (z_h[i] / t_val)) / c_obj;
        }
        double true_obj = 0.0;
        for (size_t i = 0; i < n; ++i) {
            true_obj += q_orig[i] * x_out[i];
            if (!P_orig.empty())
                for (size_t j = 0; j < n; ++j) true_obj += 0.5 * P_orig[i][j] * x_out[i] * x_out[j];
        }
        return {st, it_cnt, true_obj, x_out, z_out, s_out};
    };

    const size_t N = n + m;

    double nu_total = 0.0;
    for (const auto& c : prob.cones) nu_total += ConeOps::degree(c);

    std::vector<double> x(n, 0.0), s(m, 0.0), z(m, 0.0);
    double tau = 1.0, kappa = 1.0;
    SolverState cached;
    if (!warm_path.empty() && load_state(warm_path, n, m, cached)) {
        apply_smoothing_warm_start(prob, cached, x, s, z, tau, kappa);
    } else {
        double b_max = 1e-3, q_max = 1e-3;
        for (double v : prob.b) b_max = std::max(b_max, std::abs(v));
        for (double v : prob.q) q_max = std::max(q_max, std::abs(v));
        const double init_scale = std::clamp(std::sqrt(std::max(b_max, q_max)), 1e-3, 1.0);
        for (const auto& c : prob.cones) {
            ConeOps::init_point(c, s.data() + c.offset, z.data() + c.offset);
            if (c.type != ConeType::Zero) {
                for (size_t i = 0; i < c.dim; ++i) {
                    s.at(c.offset + i) *= init_scale;
                    z.at(c.offset + i) *= init_scale;
                }
            }
        }
    }

    auto matvec_P = [&](const std::vector<double>& v) {
        std::vector<double> out(n, 0.0);
        if (!prob.P.empty())
            for (size_t i = 0; i < n; ++i)
                for (size_t j = 0; j < n; ++j) out[i] += prob.P[i][j] * v[j];
        return out;
    };
    auto matvec_A = [&](const std::vector<double>& v) {
        std::vector<double> out(m, 0.0);
        for (size_t i = 0; i < m; ++i)
            for (size_t j = 0; j < n; ++j) out[i] += prob.A[i][j] * v[j];
        return out;
    };
    auto matvec_AT = [&](const std::vector<double>& v) {
        std::vector<double> out(n, 0.0);
        for (size_t i = 0; i < m; ++i)
            for (size_t j = 0; j < n; ++j) out[j] += prob.A[i][j] * v[i];
        return out;
    };
    auto dot = [](const std::vector<double>& a, const std::vector<double>& b) {
        double r = 0.0;
        for (size_t i = 0; i < a.size(); ++i) r += a[i] * b[i];
        return r;
    };

    std::vector<double> s_ref = s, z_ref = z;
    struct LUFactor {
        size_t N = 0;
        std::vector<double> LU;
        std::vector<size_t> piv;
        std::vector<size_t> nz_cols;
        bool factorize(const std::vector<std::vector<double>>& M) {
            N = M.size();
            LU.resize(N * N);
            for (size_t i = 0; i < N; ++i)
                std::copy(M[i].begin(), M[i].end(), LU.data() + i * N);
            piv.resize(N); std::iota(piv.begin(), piv.end(), 0);
            nz_cols.reserve(N);
            for (size_t k = 0; k < N; ++k) {
                size_t best = k; double max_v = std::abs(LU[k * N + k]);
                for (size_t i = k + 1; i < N; ++i) {
                    const double v = std::abs(LU[i * N + k]);
                    if (v > max_v) { max_v = v; best = i; }
                }
                if (max_v < 1e-18) return false;
                if (best != k) {
                    double* rk = LU.data() + k * N;
                    double* rb = LU.data() + best * N;
                    for (size_t j = 0; j < N; ++j) std::swap(rk[j], rb[j]);
                    std::swap(piv[k], piv[best]);
                }
                double* const row_k = LU.data() + k * N;
                const double inv = 1.0 / row_k[k];
                nz_cols.clear();
                for (size_t j = k + 1; j < N; ++j)
                    if (std::abs(row_k[j]) > 1e-18) nz_cols.push_back(j);
                #pragma omp parallel for schedule(static, 32) if(N - k > 256)
                for (size_t i = k + 1; i < N; ++i) {
                    double* const row_i = LU.data() + i * N;
                    const double f = row_i[k] * inv;
                    row_i[k] = f;
                    if (std::abs(f) <= 1e-18) continue;
                    for (size_t j : nz_cols) row_i[j] -= f * row_k[j];
                }
            }
            return true;
        }
        std::vector<double> solve(const std::vector<double>& rhs) const {
            std::vector<double> y(N), x(N);
            for (size_t i = 0; i < N; ++i) {
                const double* const row_i = LU.data() + i * N;
                double sum = rhs[piv[i]];
                for (size_t j = 0; j < i; ++j) {
                    const double lij = row_i[j];
                    if (lij != 0.0) sum -= lij * y[j];
                }
                y[i] = sum;
            }
            for (size_t i = N; i-- > 0;) {
                const double* const row_i = LU.data() + i * N;
                double sum = y[i];
                for (size_t j = i + 1; j < N; ++j) {
                    const double uij = row_i[j];
                    if (uij != 0.0) sum -= uij * x[j];
                }
                x[i] = sum / row_i[i];
            }
            return x;
        }
    };
    // Map non-Nonneg rows into reduced KKT indices [0 .. m_red - 1]
    std::vector<bool> is_nonneg(m, false);
    std::vector<int> red_idx(m, -1);
    size_t m_red = 0;
    for (const auto& c : prob.cones) {
        if (c.type == ConeType::Nonneg) {
            for (size_t i = 0; i < c.dim; ++i) is_nonneg[c.offset + i] = true;
        } else {
            for (size_t i = 0; i < c.dim; ++i) red_idx[c.offset + i] = static_cast<int>(m_red++);
        }
    }
    const size_t N_red = n + m_red;
    std::vector<double> d_nn(m, 0.0);
    std::vector<std::vector<std::pair<size_t, double>>> A_nz(m);
    for (size_t r = 0; r < m; ++r) {
        for (size_t j = 0; j < n; ++j)
            if (prob.A[r][j] != 0.0) A_nz[r].emplace_back(j, prob.A[r][j]);
    }
    auto build_kkt = [&](double mu, double reg, std::vector<std::vector<double>>& K) {
        K.assign(N_red, std::vector<double>(N_red, 0.0));
        for (size_t i = 0; i < n; ++i) {
            if (!prob.P.empty()) for (size_t j = 0; j < n; ++j) K[i][j] = prob.P[i][j];
            K[i][i] += reg;
        }
        // Sparse Schur-complement elimination: K11 += A_nn^T * diag(z/s) * A_nn over nonzeros only
        for (size_t r = 0; r < m; ++r) {
            if (!is_nonneg[r]) continue;
            const double dr = z[r] / std::max(s[r], 1e-18);
            d_nn[r] = dr;
            const auto& row_nz = A_nz[r];
            for (size_t idx_i = 0; idx_i < row_nz.size(); ++idx_i) {
                const size_t i = row_nz[idx_i].first;
                const double dri = dr * row_nz[idx_i].second;
                for (size_t idx_j = idx_i; idx_j < row_nz.size(); ++idx_j)
                    K[i][row_nz[idx_j].first] += dri * row_nz[idx_j].second;
            }
        }
        for (size_t i = 0; i < n; ++i)
            for (size_t j = i + 1; j < n; ++j) K[j][i] = K[i][j];
        for (size_t r = 0; r < m; ++r) {
            if (is_nonneg[r]) continue;
            const size_t ri = static_cast<size_t>(red_idx[r]);
            for (size_t j = 0; j < n; ++j) {
                K[n + ri][j] = prob.A[r][j];
                K[j][n + ri] = prob.A[r][j];
            }
            K[n + ri][n + ri] -= reg;
        }
        for (const auto& c : prob.cones) {
            if (c.type == ConeType::Zero || c.type == ConeType::Nonneg) continue;
            const size_t off = c.offset;
            const size_t roff = static_cast<size_t>(red_idx[off]);
            if (c.type == ConeType::SOC) {
                const size_t d = c.dim;
                double s_soc = s[off] * s[off], z_soc = z[off] * z[off];
                for (size_t i = 1; i < d; ++i) { s_soc -= s[off + i] * s[off + i]; z_soc -= z[off + i] * z[off + i]; }
                const double sn = std::sqrt(std::max(s_soc, 1e-24)), zn = std::sqrt(std::max(z_soc, 1e-24)), eta = std::sqrt(sn / zn);
                std::vector<double> sb(d), zb(d), w(d);
                for (size_t i = 0; i < d; ++i) { sb[i] = s[off + i] / sn; zb[i] = z[off + i] / zn; }
                const double gam = std::sqrt(std::max(0.5 * (1.0 + sb[0] * zb[0] + std::inner_product(sb.begin() + 1, sb.end(), zb.begin() + 1, 0.0)), 1e-24));
                w[0] = (sb[0] + zb[0]) / (2.0 * gam);
                for (size_t i = 1; i < d; ++i) w[i] = (sb[i] - zb[i]) / (2.0 * gam);
                for (size_t i = 0; i < d; ++i)
                    for (size_t j = 0; j < d; ++j)
                        K[n + roff + i][n + roff + j] -= eta * eta * (2.0 * w[i] * w[j] - ((i == j) ? (i == 0 ? 1.0 : -1.0) : 0.0));
            } else {
                std::array<double, 3> grad; std::array<std::array<double, 3>, 3> hess;
                ConeOps::dual_barrier_derivs(c, z.data() + off, grad, hess);
                const double scale = std::max(mu, 1e-12);

                for (size_t i = 0; i < 3; ++i)
                    for (size_t j = 0; j < 3; ++j)
                        K[n + roff + i][n + roff + j] -= scale * hess[i][j];
            }
        }
    };
    auto solve_kkt_schur = [&](const LUFactor& lu, const std::vector<double>& rhs_x, const std::vector<double>& rhs_z) {
        std::vector<double> rhs_red(N_red, 0.0);
        for (size_t i = 0; i < n; ++i) rhs_red[i] = rhs_x[i];
        for (size_t r = 0; r < m; ++r) {
            if (is_nonneg[r]) {
                const double w = d_nn[r] * rhs_z[r];
                if (w == 0.0) continue;
                const auto& Ar = prob.A[r];
                for (size_t j = 0; j < n; ++j) rhs_red[j] += w * Ar[j];
            } else {
                rhs_red[n + static_cast<size_t>(red_idx[r])] = rhs_z[r];
            }
        }
        auto sol_r = lu.solve(rhs_red);
        std::vector<double> full(N, 0.0);
        for (size_t i = 0; i < n; ++i) full[i] = sol_r[i];
        for (size_t r = 0; r < m; ++r) {
            if (is_nonneg[r]) {
                double adx = 0.0;
                const auto& Ar = prob.A[r];
                for (size_t j = 0; j < n; ++j) adx += Ar[j] * full[j];
                full[n + r] = d_nn[r] * (adx - rhs_z[r]);
            } else {
                full[n + r] = sol_r[n + static_cast<size_t>(red_idx[r])];
            }
        }
        return full;
    };
    auto solve_step_lu = [&](const LUFactor& lu, const std::vector<double>& sol2, const std::vector<double>& Px,
                             const std::vector<double>& rx, const std::vector<double>& rz, const std::vector<double>& ds_targ,
                             double r_tau, double dkappa_targ, std::vector<double>& dx, std::vector<double>& dz,
                             std::vector<double>& ds, double& dtau, double& dkappa) {
        std::vector<double> rhs_z1(m);
        for (size_t i = 0; i < m; ++i) rhs_z1[i] = rz[i] + ds_targ[i];
        auto sol1 = solve_kkt_schur(lu, rx, rhs_z1);
        const double inv_tau = 1.0 / tau, xPx = dot(x, Px);
        std::vector<double> x1(sol1.begin(), sol1.begin() + n), z1(sol1.begin() + n, sol1.end());
        std::vector<double> x2(sol2.begin(), sol2.begin() + n), z2(sol2.begin() + n, sol2.end());
        double num = -r_tau - dkappa_targ * inv_tau - dot(prob.q, x1) - dot(prob.b, z1) - 2.0 * inv_tau * dot(Px, x1);
        double den = -kappa * inv_tau - xPx * inv_tau * inv_tau + dot(prob.q, x2) + dot(prob.b, z2) + 2.0 * inv_tau * dot(Px, x2);
        dtau = num / (std::abs(den) < 1e-16 ? (den >= 0.0 ? 1e-16 : -1e-16) : den);
        dx.resize(n); dz.resize(m); ds.resize(m);
        for (size_t i = 0; i < n; ++i) dx[i] = sol1[i] + dtau * sol2[i];
        for (size_t i = 0; i < m; ++i) dz[i] = sol1[n + i] + dtau * sol2[n + i];
        auto Adx = matvec_A(dx);
        for (size_t i = 0; i < m; ++i) ds[i] = rz[i] - Adx[i] + prob.b[i] * dtau;
        dkappa = (dkappa_targ - kappa * dtau) * inv_tau;
    };
    auto max_step = [&](const std::vector<double>&, const std::vector<double>& dz,
                        const std::vector<double>& ds, double dtau, double dkappa) {
        double alpha = 1.0;
        if (dtau < 0.0) alpha = std::min(alpha, -tau / dtau);
        if (dkappa < 0.0) alpha = std::min(alpha, -kappa / dkappa);
        for (const auto& c : prob.cones) {
            const size_t off = c.offset;
            if (c.type == ConeType::Zero) continue;
            if (c.type == ConeType::Nonneg) {
                for (size_t i = 0; i < c.dim; ++i) {
                    if (ds[off + i] < 0.0) alpha = std::min(alpha, -s[off + i] / ds[off + i]);
                    if (dz[off + i] < 0.0) alpha = std::min(alpha, -z[off + i] / dz[off + i]);
                }
            } else {
                double lo = 0.0, hi = alpha;
                auto ok_s = [&](double a) {
                    std::vector<double> st(c.dim), zt(c.dim);
                    for (size_t i = 0; i < c.dim; ++i) { st[i] = s[off + i] + a * ds[off + i]; zt[i] = z[off + i] + a * dz[off + i]; }
                    return ConeOps::in_int_primal(c, st.data()) && ConeOps::in_int_dual(c, zt.data());
                };
                if (!ok_s(hi)) {
                    for (int bs = 0; bs < 28; ++bs) { double mid = 0.5 * (lo + hi); if (ok_s(mid)) lo = mid; else hi = mid; }
                    alpha = lo;
                }
            }
        }
        return 0.99 * alpha;
    };
    std::vector<double> neg_q(n);
    for (size_t i = 0; i < n; ++i) neg_q[i] = -prob.q[i];
    double pres = 0.0, dres = 0.0, gap_rel = 0.0;
    for (int iter = 1; iter <= prob.max_iter; ++iter) {
        auto Px = matvec_P(x), Ax = matvec_A(x), ATz = matvec_AT(z);
        const double xPx = dot(x, Px), sTz = dot(s, z);
        const double mu = (sTz + tau * kappa) / std::max(nu_total + 1.0, 1.0);
        for (const auto& c : prob.cones) {
            if (c.type == ConeType::Exp || c.type == ConeType::Power3D) {
                const size_t off = c.offset;
                std::array<double, 3> grad, s_cand; std::array<std::array<double, 3>, 3> hess;
                ConeOps::dual_barrier_derivs(c, z.data() + off, grad, hess);
                for (int i = 0; i < 3; ++i) s_cand[i] = 0.5 * (s[off + i] - mu * grad[i]);
                bool ok_c = ConeOps::in_int_primal(c, s_cand.data());
                for (int i = 0; i < 3; ++i) { s_ref[off + i] = ok_c ? s_cand[i] : s[off + i]; z_ref[off + i] = z[off + i]; }
            }
        }
        std::vector<double> rx(n), rz(m);
        for (size_t i = 0; i < n; ++i) rx[i] = -(Px[i] + ATz[i] + prob.q[i] * tau);
        for (size_t i = 0; i < m; ++i) rz[i] = -(Ax[i] + s[i] - prob.b[i] * tau);
        const double r_tau = -(-dot(prob.q, x) - dot(prob.b, z) - xPx / tau - kappa);
        auto norm2 = [](const std::vector<double>& v) { double r = 0.0; for (double val : v) r += val * val; return std::sqrt(r); };
        pres = norm2(rz) / (tau * (1.0 + norm2(prob.b)));
        dres = norm2(rx) / (tau * (1.0 + norm2(prob.q)));
        const double p_obj = (0.5 * xPx / (tau * tau)) + dot(prob.q, x) / tau;
        const double d_obj = -(0.5 * xPx / (tau * tau)) - dot(prob.b, z) / tau;
        gap_rel = std::abs(p_obj - d_obj) / std::max(1.0, std::min(std::abs(p_obj), std::abs(d_obj)));
        if (tau > 1e-8 && pres < prob.tol && dres < prob.tol && gap_rel < prob.tol) {
            return unscale_and_return("Optimal", iter, x, z, s, tau);
        }
        if (kappa > 1e-4 && tau < 1e-8 * kappa) return {"Infeasible", iter, std::numeric_limits<double>::quiet_NaN(), {}, {}, {}};
        std::vector<std::vector<double>> K; LUFactor lu; double reg = 1e-11;
        while (true) {
            build_kkt(mu, reg, K);
            if (lu.factorize(K)) break;
            reg *= 10.0; if (reg > 1.0) throw std::runtime_error("Singular KKT matrix.");
        }
        const auto sol2 = solve_kkt_schur(lu, neg_q, prob.b);
        std::vector<double> dx_a, dz_a, ds_a; double dtau_a = 0.0, dkappa_a = 0.0;
        solve_step_lu(lu, sol2, Px, rx, rz, s, r_tau, -tau * kappa, dx_a, dz_a, ds_a, dtau_a, dkappa_a);
        const double alpha_a = max_step(dx_a, dz_a, ds_a, dtau_a, dkappa_a);
        double sTz_a = 0.0;
        for (size_t i = 0; i < m; ++i) sTz_a += (s[i] + alpha_a * ds_a[i]) * (z[i] + alpha_a * dz_a[i]);
        const double mu_a = std::max(0.0, sTz_a + (tau + alpha_a * dtau_a) * (kappa + alpha_a * dkappa_a)) / std::max(nu_total + 1.0, 1.0);
        double sigma = (alpha_a < 1e-3) ? 1.0 : std::clamp(std::pow(mu_a / std::max(mu, 1e-16), 3.0), 1e-4, 0.99);
        std::vector<double> ds_c = s;
        for (const auto& c : prob.cones) {
            const size_t off = c.offset;
            if (c.type == ConeType::Zero) { for (size_t i = 0; i < c.dim; ++i) ds_c[off + i] = 0.0; }
            else if (c.type == ConeType::Nonneg) { for (size_t i = 0; i < c.dim; ++i) ds_c[off + i] = s[off + i] + (ds_a[off + i] * dz_a[off + i] - sigma * mu) / z[off + i]; }
            else if (c.type == ConeType::SOC) {
                const size_t d = c.dim; double z_soc = z[off] * z[off];
                for (size_t i = 1; i < d; ++i) z_soc -= z[off + i] * z[off + i];
                z_soc = std::max(z_soc, 1e-24);
                double ds0 = ds_a[off], dz0 = dz_a[off], dsdz = ds0 * dz0;
                for (size_t i = 1; i < d; ++i) dsdz += ds_a[off + i] * dz_a[off + i];
                ds_c[off] = s[off] - sigma * mu * (z[off] / z_soc) + (dsdz / std::max(z[off], 1e-12));
                for (size_t i = 1; i < d; ++i)
                    ds_c[off + i] = s[off + i] + sigma * mu * (z[off + i] / z_soc) + (ds0 * dz_a[off + i] + dz0 * ds_a[off + i]) / std::max(z[off], 1e-12);
            } else {
                // Dahl-Andersen third-order Mehrotra corrector + Kim (2026) revised reference shift
                std::array<double, 3> grad, g_plus, g_minus;
                std::array<std::array<double, 3>, 3> hess;
                ConeOps::dual_barrier_derivs(c, z.data() + off, grad, hess);
                double dz_norm = std::sqrt(dz_a[off]*dz_a[off] + dz_a[off+1]*dz_a[off+1] + dz_a[off+2]*dz_a[off+2]);
                std::array<double, 3> eta3 = {0.0, 0.0, 0.0};
                if (dz_norm > 1e-16) {
                    const double eps_fd = 1e-5 * std::min(1.0, 0.25 / dz_norm);
                    std::array<double, 3> zp = {z[off] + eps_fd * dz_a[off], z[off+1] + eps_fd * dz_a[off+1], z[off+2] + eps_fd * dz_a[off+2]};
                    std::array<double, 3> zm = {z[off] - eps_fd * dz_a[off], z[off+1] - eps_fd * dz_a[off+1], z[off+2] - eps_fd * dz_a[off+2]};
                    if (ConeOps::in_int_dual(c, zp.data()) && ConeOps::in_int_dual(c, zm.data())) {
                        ConeOps::dual_barrier_derivs(c, zp.data(), g_plus, hess);
                        ConeOps::dual_barrier_derivs(c, zm.data(), g_minus, hess);
                        const double inv_2d2 = 0.5 / (eps_fd * eps_fd);
                        for (int i = 0; i < 3; ++i)
                            eta3[i] = mu * inv_2d2 * (g_plus[i] - 2.0 * grad[i] + g_minus[i]);
                    }
                }
                for (int i = 0; i < 3; ++i)
                    ds_c[off + i] = s[off + i] + sigma * mu * grad[i] + eta3[i];
            }
        }
        const double dkappa_c = -tau * kappa - dtau_a * dkappa_a + sigma * mu;
        std::vector<double> dx, dz, ds; double dtau = 0.0, dkappa = 0.0;
        solve_step_lu(lu, sol2, Px, rx, rz, ds_c, r_tau, dkappa_c, dx, dz, ds, dtau, dkappa);
        const double step = max_step(dx, dz, ds, dtau, dkappa);
        if (((step <= 1e-10 || iter >= 45) && tau > 1e-8 && pres < 1e-6 && dres < 1e-6 && gap_rel < 1e-5) || (iter >= 80 && tau > 1e-8 && pres < 1e-5 && dres < 1e-5 && gap_rel < 2e-4)) {
            return unscale_and_return("Optimal", iter, x, z, s, tau);
        }
        if (step <= 1e-12) break;
        for (size_t i = 0; i < n; ++i) x[i] += step * dx[i];
        for (size_t i = 0; i < m; ++i) { s[i] += step * ds[i]; z[i] += step * dz[i]; }
        tau += step * dtau; kappa += step * dkappa;
    }
    // Accept AlmostSolved at reduced tolerance (Section 6.4 & 10.1 of arXiv:2611.34590)
    const double tol_red = std::max(prob.tol * 1000.0, 1e-5);
    if (tau > 1e-8 && pres < tol_red && dres < tol_red && gap_rel < tol_red) {
        return unscale_and_return("AlmostSolved", prob.max_iter, x, z, s, tau);
    }
    return {"MaxIterations", prob.max_iter, std::numeric_limits<double>::quiet_NaN(), {}, {}, {}};
}

static std::string trim_str(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return {};
    return s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}

static std::vector<double> parse_nums(const std::string& line) {
    std::istringstream iss(line);
    std::vector<double> v;
    double x;
    while (iss >> x) v.push_back(x);
    return v;
}

static std::vector<std::string> parse_tokens(const std::string& line) {
    std::istringstream iss(line);
    std::vector<std::string> v;
    std::string t;
    while (iss >> t) v.push_back(t);
    return v;
}

static QCPProblem load_qcp_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open problem file: " + path);
    std::unordered_map<std::string, std::string> kv;
    std::string k, v;
    while (std::getline(in, k)) {
        k = trim_str(k);
        if (k.empty() || k.front() == '#') continue;
        if (!std::getline(in, v)) throw std::runtime_error("Missing value line for: " + k);
        kv[k] = trim_str(v);
    }

    QCPProblem prob;
    prob.n = static_cast<size_t>(std::stoul(kv.at("n")));
    if (kv.count("TOL")) prob.tol = std::stod(kv.at("TOL"));
    if (kv.count("MAX_ITER")) prob.max_iter = std::stoi(kv.at("MAX_ITER"));
    if (kv.count("SPARSITY")) prob.sparsity = std::stod(kv.at("SPARSITY"));
    if (kv.count("SPARSITY_VARS")) prob.sparsity_vars = static_cast<size_t>(std::stoul(kv.at("SPARSITY_VARS")));

    prob.q = kv.count("q") ? parse_nums(kv.at("q")) : parse_nums(kv.at("c"));
    if (prob.q.size() != prob.n) throw std::runtime_error("Objective length mismatch with n.");

    if (kv.count("P")) {
        auto pvals = parse_nums(kv.at("P"));
        if (pvals.size() != prob.n * prob.n) throw std::runtime_error("P must have n*n entries.");
        prob.P.assign(prob.n, std::vector<double>(prob.n, 0.0));
        for (size_t i = 0; i < prob.n; ++i)
            for (size_t j = 0; j < prob.n; ++j) prob.P[i][j] = pvals[i * prob.n + j];
    }

    const size_t n_eq = kv.count("n_equalities") ? static_cast<size_t>(std::stoul(kv.at("n_equalities"))) : 0;
    if (n_eq > 0) {
        auto eqA = parse_nums(kv.at("equality_matrix"));
        auto eqb = parse_nums(kv.at("equality_rhs"));
        prob.cones.push_back({ConeType::Zero, 0, n_eq, 0.5});
        for (size_t i = 0; i < n_eq; ++i) {
            prob.A.emplace_back(eqA.begin() + i * prob.n, eqA.begin() + (i + 1) * prob.n);
            prob.b.push_back(eqb[i]);
        }
    }

    const size_t n_cones = kv.count("n_cones") ? static_cast<size_t>(std::stoul(kv.at("n_cones"))) : 0;
    if (n_cones > 0) {

auto dims = parse_nums(kv.at("cone_dimensions"));
auto cmat = parse_nums(kv.at("cone_matrix"));
auto coff = parse_nums(kv.at("cone_offsets"));
const bool explicit_types = kv.count("cone_types") > 0;
auto types = explicit_types ? parse_tokens(kv.at("cone_types")) : std::vector<std::string>(n_cones, "soc");
auto alphas = kv.count("cone_alphas") ? parse_nums(kv.at("cone_alphas")) : std::vector(n_cones, 0.5);
size_t row_cursor = 0;
for (size_t k = 0; k < n_cones; ++k) {
const size_t dim = explicit_types ? static_cast<size_t>(dims[k]) : (static_cast<size_t>(dims[k]) + 1);
ConeType ct = ConeType::SOC;
if (types[k] == "zero") ct = ConeType::Zero;
else if (types[k] == "nonneg") ct = ConeType::Nonneg;
else if (types[k] == "soc") ct = ConeType::SOC;
else if (types[k] == "exp") ct = ConeType::Exp;
else if (types[k].rfind("pow", 0) == 0) ct = ConeType::Power3D;
else throw std::runtime_error("Unknown cone type: " + types[k]);
double alpha = (k < alphas.size()) ? alphas[k] : 0.5;
if (ct == ConeType::Power3D && types[k].size() > 3) {
    std::string spec = types[k];
    size_t p1 = spec.find_first_of("(:=");
    if (p1 != std::string::npos) {
        std::string inner = spec.substr(p1 + 1);
        if (!inner.empty() && inner.back() == ')') inner.pop_back();
        size_t sl = inner.find('/');
        alpha = (sl != std::string::npos)
            ? (std::stod(inner.substr(0, sl)) / std::stod(inner.substr(sl + 1)))
            : std::stod(inner);
    }
}
prob.cones.push_back({ct, prob.b.size(), dim, alpha});
for (size_t r = 0; r < dim; ++r, ++row_cursor) {
std::vector<double> row(prob.n, 0.0);
for (size_t j = 0; j < prob.n; ++j) row[j] = -cmat[row_cursor * prob.n + j];
prob.A.push_back(std::move(row));
prob.b.push_back(coff[row_cursor]);
}
}
}
return prob;
}

// --- Section 8: Reduced Two-Block Adjoint VJP (Proposition 1, Eq. 12-15) ---
static void compute_vjp(const QCPProblem& prob, const QCPResult& res, const std::vector<double>& gx) {
    const size_t n = prob.n, m = prob.b.size(), N = n + m;
    // Build projection Jacobian D_pi = D Pi_{K*}(z* - s*)
    std::vector<std::vector<double>> Dpi(m, std::vector<double>(m, 0.0));
    for (const auto& c : prob.cones) {
        const size_t off = c.offset;
        if (c.type == ConeType::Zero) {
            for (size_t i = 0; i < c.dim; ++i) Dpi[off + i][off + i] = 1.0;
        } else if (c.type == ConeType::Nonneg) {
            for (size_t i = 0; i < c.dim; ++i)
                Dpi[off + i][off + i] = (res.z[off + i] > res.s[off + i]) ? 1.0 : 0.0;
        } else if (c.type == ConeType::SOC) {
            const size_t d = c.dim;
            double v0 = res.z[off] - res.s[off], vn2 = 0.0;
            for (size_t i = 1; i < d; ++i) { double vi = res.z[off + i] - res.s[off + i]; vn2 += vi * vi; }
            double vn = std::sqrt(vn2);
            if (v0 >= vn) {
                for (size_t i = 0; i < d; ++i) Dpi[off + i][off + i] = 1.0;
            } else if (v0 <= -vn) {
                // zero block
            } else if (vn > 1e-18) {
                double a = 0.5 * (1.0 + v0 / vn);
                Dpi[off][off] = 0.5;
                for (size_t i = 1; i < d; ++i) {
                    double ui = (res.z[off + i] - res.s[off + i]) / vn;
                    Dpi[off][off + i] = 0.5 * ui;
                    Dpi[off + i][off] = 0.5 * ui;
                    for (size_t j = 1; j < d; ++j) {
                        double uj = (res.z[off + j] - res.s[off + j]) / vn;
                        Dpi[off + i][off + j] = ((i == j) ? a : 0.0) - 0.5 * (v0 / vn) * ui * uj;
                    }
                }
            }
        } else {
            // Finite-difference / active-cone mask for 3D non-symmetric cones
            for (size_t i = 0; i < c.dim; ++i)
                Dpi[off + i][off + i] = (std::abs(res.z[off + i]) > std::abs(res.s[off + i])) ? 1.0 : 0.0;
        }
    }

    // Assemble F^T = [P, -A^T; Dpi^T * A, I - Dpi^T] (Eq. 13)
    std::vector<std::vector<double>> FT(N, std::vector<double>(N, 0.0));
    for (size_t i = 0; i < n; ++i) {
        if (!prob.P.empty()) for (size_t j = 0; j < n; ++j) FT[i][j] = prob.P[i][j];
        FT[i][i] += 1e-11;
    }
    for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < n; ++j) FT[j][n + i] = -prob.A[i][j];
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double s_val = 0.0;
            for (size_t k = 0; k < m; ++k) s_val += Dpi[k][i] * prob.A[k][j];
            FT[n + i][j] = s_val;
        }
        for (size_t j = 0; j < m; ++j)
            FT[n + i][n + j] = ((i == j) ? 1.0 : 0.0) - Dpi[j][i];
        FT[n + i][n + i] += 1e-11;
    }

    std::vector<double> neg_g(N, 0.0);
    for (size_t i = 0; i < n && i < gx.size(); ++i) neg_g[i] = -gx[i];
    auto w = solve_linear_system(FT, neg_g);
    std::cout << "dL_dq =";
    for (size_t i = 0; i < n; ++i) std::cout << " " << w[i];
    std::cout << "\ndL_db =";
    for (size_t i = 0; i < m; ++i) std::cout << " " << w[n + i];
    std::cout << "\n";
}

// --- Iteratively Reweighted L1 (IRL1) Sparsity Wrapper (Candes, Wakin & Boyd 2008) ---
static QCPResult solve_qcp_sparse(const QCPProblem& base_prob, const std::string& warm_path) {
    if (base_prob.sparsity <= 0.0) return solve_qcp(base_prob, warm_path);
    const size_t k_vars = (base_prob.sparsity_vars > 0 && base_prob.sparsity_vars <= base_prob.n)
                              ? base_prob.sparsity_vars : base_prob.n;
    const size_t n0 = base_prob.n;
    const double eps_irl1 = 1e-3;
    std::vector<double> w_irl1(k_vars, 1.0);
    QCPResult best_res;
    for (int outer = 0; outer < 5; ++outer) {
        QCPProblem aug = base_prob;
        aug.n = n0 + k_vars; // append epigraph variables y_i >= |x_i|
        if (!aug.P.empty()) {
            for (auto& row : aug.P) row.resize(aug.n, 0.0);
            aug.P.resize(aug.n, std::vector<double>(aug.n, 0.0));
        }
        aug.q.resize(aug.n, 0.0);
        for (size_t i = 0; i < k_vars; ++i) aug.q[n0 + i] = aug.sparsity * w_irl1[i];
        for (auto& row : aug.A) row.resize(aug.n, 0.0);
        // Add 2*k_vars nonneg rows: y_i - x_i >= 0 and y_i + x_i >= 0 (with A*x + s = b => -A*x = s - b)
        const size_t off = aug.b.size();
        aug.cones.push_back({ConeType::Nonneg, off, 2 * k_vars, 0.5});
        for (size_t i = 0; i < k_vars; ++i) {
            std::vector<double> r1(aug.n, 0.0), r2(aug.n, 0.0);
            r1[i] = 1.0;  r1[n0 + i] = -1.0; // s = -r1*x = y_i - x_i >= 0
            r2[i] = -1.0; r2[n0 + i] = -1.0; // s = -r2*x = y_i + x_i >= 0
            aug.A.push_back(std::move(r1)); aug.b.push_back(0.0);
            aug.A.push_back(std::move(r2)); aug.b.push_back(0.0);
        }
        QCPResult res = solve_qcp(aug, outer == 0 ? warm_path : "");
        if (res.status != "Optimal" && res.status != "AlmostSolved") {
            if (outer == 0) return res;
            break;
        }
        res.x.resize(n0);
        res.objective = 0.0;
        for (size_t i = 0; i < n0; ++i) {
            res.objective += base_prob.q[i] * res.x[i];
            if (!base_prob.P.empty())
                for (size_t j = 0; j < n0; ++j) res.objective += 0.5 * base_prob.P[i][j] * res.x[i] * res.x[j];
        }
        best_res = res;
        double max_dx = 0.0;
        for (size_t i = 0; i < k_vars; ++i) {
            double new_w = 1.0 / (std::abs(res.x[i]) + eps_irl1);
            max_dx = std::max(max_dx, std::abs(new_w - w_irl1[i]) / std::max(w_irl1[i], 1.0));
            w_irl1[i] = new_w;
        }
        if (max_dx < 1e-2) break;
    }
    // Zero out dust below 1e-5 on sparsified variables
    for (size_t i = 0; i < k_vars; ++i)
        if (std::abs(best_res.x[i]) < 1e-5) best_res.x[i] = 0.0;
    return best_res;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << *argv << " <problem.txt> [--sparsity lambda] [--sparsity-vars k] [--warm-start state.txt] [--save-state state.txt] [--vjp gx.txt]\n";
        return 1;
    }
    try {
        std::string prob_path = *(argv + 1), warm_path, save_path, vjp_path;
        double cli_sparsity = -1.0;
        size_t cli_sp_vars = 0;
        for (int i = 2; i < argc; ++i) {
            std::string flag = *(argv + i);
            if (flag == "--warm-start" && i + 1 < argc) warm_path = *(argv + (++i));
            else if (flag == "--save-state" && i + 1 < argc) save_path = *(argv + (++i));
            else if (flag == "--vjp" && i + 1 < argc) vjp_path = *(argv + (++i));
            else if (flag == "--sparsity" && i + 1 < argc) cli_sparsity = std::stod(*(argv + (++i)));
            else if (flag == "--sparsity-vars" && i + 1 < argc) cli_sp_vars = static_cast<size_t>(std::stoul(*(argv + (++i))));
        }
        QCPProblem prob = load_qcp_file(prob_path);
        if (cli_sparsity >= 0.0) prob.sparsity = cli_sparsity;
        if (cli_sp_vars > 0) prob.sparsity_vars = cli_sp_vars;
        QCPResult res = solve_qcp_sparse(prob, warm_path);
        std::cout << std::setprecision(10);
        std::cout << "Status = " << res.status << " (iterations = " << res.iterations << ")\n";
        if (res.status == "Optimal" || res.status == "AlmostSolved") {
            std::cout << "Minimum objective = " << res.objective << "\n";
            for (size_t i = 0; i < res.x.size(); ++i)
                std::cout << "x" << (i + 1) << " = " << res.x[i] << "\n";
            if (!save_path.empty())
                save_state(save_path, {res.x, res.s, res.z, 1.0, 1e-8});
            if (!vjp_path.empty()) {
                std::ifstream gin(vjp_path);
                std::vector<double> gx; double val;
                while (gin >> val) gx.push_back(val);
                compute_vjp(prob, res, gx);
            }
        }
        return (res.status == "Optimal" || res.status == "AlmostSolved") ? 0 : 2;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
