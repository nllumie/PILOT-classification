// C++ implementation of the binary PILOT classification tree
// (pilot_classification.tree.PILOTClassifier, backend="cpp").
//
// It follows the Python implementation step by step (same node kinds, same
// candidate order, same strict "<" tie-breaking, same Newton screening and
// forced split). Two deliberate differences:
//   * each correction is fitted by Newton's method with a backtracking line
//     search instead of SciPy's L-BFGS-B. Every fit is a strictly convex
//     problem (logistic loss + ridge penalty), so both converge to the same
//     unique minimiser; Newton gets there more precisely, so penalised
//     objectives can differ in the last ~1e-9;
//   * node-level feature sampling calls back into Python, so the trees use
//     exactly the same NumPy random stream as the Python backend.
//
// Dependency-free C++17 (no Armadillo/BLAS): every fit has 1 or 2 free
// coefficients per side, so all linear algebra is closed-form 2x2.
// Exposed through a plain C ABI and loaded with ctypes (see _cpp.py).
//
// Build: python -m pilot_classification.build_cpp

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#if defined(_WIN32)
#define PILOT_EXPORT extern "C" __declspec(dllexport)
#else
#define PILOT_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr double kLog2 = 0.693147180559945309417232121458176568;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

enum Kind : int32_t { TERMINAL = 0, CON = 1, LIN = 2, PCON = 3, PLOGIT = 4 };

// Base complexities v, indexed by Kind (as _BASE_COMPLEXITY in tree.py).
constexpr double kBaseComplexity[5] = {0.0, 1.0, 2.0, 5.0, 7.0};

// NumPy's pairwise summation for contiguous float64 (np.sum / np.mean), so
// sums agree with the Python backend bit for bit.
double pairwise_sum(const double* a, int64_t n) {
    if (n < 8) {
        double res = 0.0;
        for (int64_t i = 0; i < n; ++i) res += a[i];
        return res;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; ++j) r[j] = a[j];
        int64_t i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; ++j) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i];
        return res;
    }
    int64_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
}

// np.sum(array) for a contiguous float64 array: NumPy reduces with the first
// element as the start value and pairwise-sums the rest.
double np_sum(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    return v[0] + pairwise_sum(v.data() + 1, static_cast<int64_t>(v.size()) - 1);
}

// np.logaddexp(0, s)
inline double logaddexp0(double s) {
    if (s == 0.0) return kLog2;
    const double tmp = -s;
    if (tmp > 0) return std::log1p(std::exp(-tmp));
    return s + std::log1p(std::exp(tmp));
}

// scipy.special.expit
inline double expit(double x) {
    if (x < 0) {
        const double e = std::exp(x);
        return e / (1.0 + e);
    }
    return 1.0 / (1.0 + std::exp(-x));
}

struct Params {
    double lambda0, lambda1, alpha;
    int64_t max_depth, max_model_depth, min_samples_fit, min_samples_leaf;
    int64_t max_features_node;  // < 0 means None
    int32_t newton;             // 0 exact, 1 newton
    int64_t top_k, forced_split_depth;
    int32_t kind_mask = (1 << CON) | (1 << LIN) | (1 << PCON) | (1 << PLOGIT);  // allowed node types
    // Candidate ties: 0 = original rule (strictly smaller delta wins); > 0 = deltas within this
    // relative tolerance are ties, broken by feature index, then threshold, then node type, and
    // the Newton screening pool is sorted by (approximate delta, feature, threshold).
    double tie_tol = 0.0;
};

struct Node {
    int32_t kind = TERMINAL;
    int64_t feature = -1;
    double threshold = kNaN, mean = kNaN, scale = kNaN;
    double coef[4] = {kNaN, kNaN, kNaN, kNaN};
    int64_t left = -1, right = -1;
};

struct Candidate {
    bool valid = false;
    int32_t kind = TERMINAL;
    double delta = kInf;
    double coef[4] = {kNaN, kNaN, kNaN, kNaN};
    int64_t feature = -1;
    double threshold = kNaN, mean = kNaN, scale = kNaN;
};

typedef void (*choose_cb)(int64_t n_usable, const int64_t* usable, int64_t k, int64_t* out);

struct Standardized {
    double mean = 0.0, scale = 0.0;
    bool ok = false;
    std::vector<double> z;
};

// PILOTClassifier._standardize
Standardized standardize(const std::vector<double>& values) {
    Standardized out;
    const int64_t n = static_cast<int64_t>(values.size());
    double magnitude = 0.0;
    for (double v : values) magnitude = std::max(magnitude, std::fabs(v));
    if (magnitude == 0.0) return out;
    std::vector<double> tmp(n);
    for (int64_t i = 0; i < n; ++i) tmp[i] = values[i] / magnitude;
    const double mean = magnitude * (np_sum(tmp) / static_cast<double>(n));
    out.mean = mean;
    std::vector<double> dev(n);
    double dscale = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        dev[i] = values[i] - mean;
        dscale = std::max(dscale, std::fabs(dev[i]));
    }
    if (dscale == 0.0) return out;
    for (int64_t i = 0; i < n; ++i) {
        const double q = dev[i] / dscale;
        tmp[i] = q * q;
    }
    const double scale = dscale * std::sqrt(np_sum(tmp) / static_cast<double>(n));
    if (!std::isfinite(scale) || scale <= 0.0) return out;
    out.scale = scale;
    out.z.resize(n);
    for (int64_t i = 0; i < n; ++i) out.z[i] = dev[i] / scale;
    out.ok = true;
    return out;
}

class Tree {
public:
    Tree(const double* X, const double* y, int64_t n, int64_t p, const Params& prm,
         double initial_score, choose_cb cb)
        : X_(X), y_(y), n_(n), p_(p), prm_(prm), cb_(cb) {
        scores_.assign(static_cast<size_t>(n), initial_score);
    }

    void fit() {
        std::vector<int64_t> root(static_cast<size_t>(n_));
        std::iota(root.begin(), root.end(), int64_t{0});
        grow(root, 0, 0);
    }

    std::vector<Node> nodes;
    std::vector<double> scores_;
    int64_t n_exact_fits = 0, n_approx_candidates = 0, n_nonconverged = 0;

private:
    const double* X_;  // column-major: feature f of row i at X_[f * n_ + i]
    const double* y_;
    int64_t n_, p_;
    Params prm_;
    choose_cb cb_;

    // Node-local working data (valid during best_candidate of one node).
    std::vector<double> s_, yl_;

    double x(int64_t row, int64_t f) const { return X_[f * n_ + row]; }

    bool allow(int32_t kind) const { return ((prm_.kind_mask >> kind) & 1) != 0; }

    double complexity_penalty(int32_t kind, int64_t m) const {
        const double dof = 1.0 + prm_.alpha * (kBaseComplexity[kind] - 1.0);
        return dof * std::log(static_cast<double>(m));
    }

    // 2 * np.sum(logaddexp(0, eta) - y * eta) over all node rows, with
    // eta = s + correction (correction given per local row).
    double twice_nll(const std::vector<double>& correction) const {
        const size_t m = s_.size();
        std::vector<double> terms(m);
        for (size_t i = 0; i < m; ++i) {
            const double eta = s_[i] + correction[i];
            terms[i] = logaddexp0(eta) - yl_[i] * eta;
        }
        return 2.0 * np_sum(terms);
    }

    // Newton fit of b0 (+ b1 * z) on the local rows `rows`, minimising
    // 2*sum(softplus(s + eta) - y*(s + eta)) + lam0*b0^2 + lam1*b1^2.
    // With z == nullptr only b0 is free. Returns false if not finite.
    // Objective, half gradient and half Hessian at (c0, c1) in one pass
    // (one exp and one log1p per row).
    struct Eval {
        double f, g0, g1, h00, h01, h11;
    };
    Eval evaluate(const int64_t* rows, int64_t count, const double* z, double lam0, double lam1,
                  double c0, double c1) const {
        const bool two = (z != nullptr);
        double f = 0.0, g0 = 0.0, g1 = 0.0, h00 = 0.0, h01 = 0.0, h11 = 0.0;
        for (int64_t k = 0; k < count; ++k) {
            const int64_t i = rows[k];
            const double zi = two ? z[i] : 0.0;
            const double eta = s_[i] + c0 + c1 * zi;
            const double e = std::exp(-std::fabs(eta));
            const double softplus = (eta > 0 ? eta : 0.0) + std::log1p(e);
            const double pr = eta >= 0 ? 1.0 / (1.0 + e) : e / (1.0 + e);
            const double r = pr - yl_[i];
            const double w = pr * (1.0 - pr);
            f += softplus - yl_[i] * eta;
            g0 += r;
            h00 += w;
            if (two) {
                g1 += r * zi;
                h01 += w * zi;
                h11 += w * zi * zi;
            }
        }
        Eval ev;
        ev.f = 2.0 * f + lam0 * c0 * c0 + (two ? lam1 * c1 * c1 : 0.0);
        ev.g0 = g0 + lam0 * c0;
        ev.g1 = two ? g1 + lam1 * c1 : 0.0;
        ev.h00 = h00 + lam0;
        ev.h01 = h01;
        ev.h11 = two ? h11 + lam1 : 1.0;
        return ev;
    }

    // Newton fit of b0 (+ b1 * z) on the local rows `rows`, minimising
    // 2*sum(softplus(s + eta) - y*(s + eta)) + lam0*b0^2 + lam1*b1^2
    // (strictly convex). With z == nullptr only b0 is free. Returns false
    // if the result is not finite.
    bool fit_side(const int64_t* rows, int64_t count, const double* z,
                  double lam0, double lam1, double& b0, double& b1) const {
        b0 = 0.0;
        b1 = 0.0;
        const bool two = (z != nullptr);
        Eval cur = evaluate(rows, count, z, lam0, lam1, b0, b1);
        for (int iter = 0; iter < 100; ++iter) {
            if (!std::isfinite(cur.f) || !std::isfinite(cur.g0) || !std::isfinite(cur.g1)) return false;
            if (2.0 * std::max(std::fabs(cur.g0), std::fabs(cur.g1)) < 1e-10) break;
            double d0, d1 = 0.0;
            if (two) {
                const double det = cur.h00 * cur.h11 - cur.h01 * cur.h01;
                d0 = -(cur.h11 * cur.g0 - cur.h01 * cur.g1) / det;
                d1 = -(cur.h00 * cur.g1 - cur.h01 * cur.g0) / det;
            } else {
                d0 = -cur.g0 / cur.h00;
            }
            const double slope = 2.0 * (cur.g0 * d0 + cur.g1 * d1);
            if (!(slope < 0.0)) break;  // no descent direction left (at the minimum)
            // Newton decrement: the predicted decrease is -slope/2. Stop once it
            // is below rounding level of the objective (tighter than the
            // relative ftol=1e-12 used with L-BFGS-B in tree.py).
            if (-0.5 * slope <= 1e-14 * (1.0 + std::fabs(cur.f))) break;
            double t = 1.0;
            bool moved = false;
            Eval next{};
            for (int ls = 0; ls < 40; ++ls) {
                next = evaluate(rows, count, z, lam0, lam1, b0 + t * d0, b1 + t * d1);
                if (std::isfinite(next.f) && next.f <= cur.f + 1e-4 * t * slope) {
                    moved = true;
                    break;
                }
                t *= 0.5;
            }
            if (!moved) break;  // no further decrease representable: at the minimum
            const double step = std::max(std::fabs(t * d0), std::fabs(t * d1));
            b0 += t * d0;
            b1 += t * d1;
            cur = next;
            if (step < 1e-14 * (1.0 + std::max(std::fabs(b0), std::fabs(b1)))) break;
        }
        return std::isfinite(b0) && std::isfinite(b1) && std::isfinite(cur.f);
    }

    // PILOTClassifier._make_candidate for every kind. For pcon/plogit the
    // rows are split by `order` (sorted positions) at left_count; z may be
    // nullptr for con/pcon.
    Candidate make_candidate(int32_t kind, double baseline, const std::vector<int64_t>& all_rows,
                             const int64_t* order, int64_t left_count, const double* z,
                             int64_t feature, double threshold, double mean, double scale) {
        ++n_exact_fits;
        Candidate c;
        const int64_t m = static_cast<int64_t>(s_.size());
        std::vector<double> correction(static_cast<size_t>(m), 0.0);
        double penalty_sum = 0.0;
        const double l0 = prm_.lambda0, l1 = prm_.lambda1;
        if (kind == CON || kind == LIN) {
            double b0, b1;
            if (!fit_side(all_rows.data(), m, kind == LIN ? z : nullptr, l0, l1, b0, b1)) {
                ++n_nonconverged;
                return c;
            }
            c.coef[0] = b0;
            if (kind == LIN) c.coef[1] = b1;
            for (int64_t i = 0; i < m; ++i)
                correction[i] = (kind == LIN) ? b0 + b1 * z[i] : b0;
            penalty_sum = l0 * b0 * b0 + (kind == LIN ? l1 * b1 * b1 : 0.0);
        } else {
            const bool slope = (kind == PLOGIT);
            double bl0, bl1, br0, br1;
            if (!fit_side(order, left_count, slope ? z : nullptr, l0, l1, bl0, bl1) ||
                !fit_side(order + left_count, m - left_count, slope ? z : nullptr, l0, l1, br0, br1)) {
                ++n_nonconverged;
                return c;
            }
            for (int64_t k = 0; k < left_count; ++k) {
                const int64_t i = order[k];
                correction[i] = slope ? bl0 + bl1 * z[i] : bl0;
            }
            for (int64_t k = left_count; k < m; ++k) {
                const int64_t i = order[k];
                correction[i] = slope ? br0 + br1 * z[i] : br0;
            }
            if (slope) {
                c.coef[0] = bl0; c.coef[1] = bl1; c.coef[2] = br0; c.coef[3] = br1;
                penalty_sum = l0 * bl0 * bl0 + l1 * bl1 * bl1 + l0 * br0 * br0 + l1 * br1 * br1;
            } else {
                c.coef[0] = bl0; c.coef[1] = br0;
                penalty_sum = l0 * bl0 * bl0 + l0 * br0 * br0;
            }
        }
        const double objective = twice_nll(correction) + penalty_sum;
        if (!std::isfinite(objective)) {
            ++n_nonconverged;
            return c;
        }
        c.valid = true;
        c.kind = kind;
        c.delta = objective - baseline + complexity_penalty(kind, m);
        c.feature = feature;
        c.threshold = threshold;
        c.mean = mean;
        c.scale = scale;
        return c;
    }

    struct Approx {
        double delta;
        int32_t kind;
        int64_t feature;
        double threshold;
    };

    // a before b on a tie: feature index, then threshold (NaN = none = first), then kind
    static bool tie_key_less(const Candidate& a, const Candidate& b) {
        if (a.feature != b.feature) return a.feature < b.feature;
        const double ta = std::isnan(a.threshold) ? -kInf : a.threshold;
        const double tb = std::isnan(b.threshold) ? -kInf : b.threshold;
        if (ta != tb) return ta < tb;
        return a.kind < b.kind;
    }
    bool less(const Candidate& a, const Candidate& b) const {
        if (prm_.tie_tol <= 0.0) return a.delta < b.delta;
        const double tol = prm_.tie_tol * std::max({1.0, std::fabs(a.delta), std::fabs(b.delta)});
        if (a.delta < b.delta - tol) return true;
        if (a.delta > b.delta + tol) return false;
        return tie_key_less(a, b);
    }
    void better_split(Candidate& current, const Candidate& cand) const {
        if (!cand.valid) return;
        if (!current.valid || less(cand, current)) current = cand;
    }
    void better(Candidate& best, const Candidate& cand) const {
        if (!cand.valid) return;
        if (best.valid ? less(cand, best) : cand.delta < 0.0) best = cand;
    }

    // Local data of one feature in a node: values, sort order, standardisation.
    struct FeatureData {
        std::vector<double> values;
        std::vector<int64_t> order;
        Standardized st;
    };

    void load_feature(const std::vector<int64_t>& idx, int64_t f, FeatureData& fd, bool need_order) {
        const int64_t m = static_cast<int64_t>(idx.size());
        fd.values.resize(m);
        for (int64_t i = 0; i < m; ++i) fd.values[i] = x(idx[i], f);
        fd.st = standardize(fd.values);
        if (need_order) {
            fd.order.resize(m);
            std::iota(fd.order.begin(), fd.order.end(), int64_t{0});
            std::stable_sort(fd.order.begin(), fd.order.end(),
                             [&](int64_t a, int64_t b) { return fd.values[a] < fd.values[b]; });
        }
    }

    // PILOTClassifier._best_candidate
    Candidate best_candidate(const std::vector<int64_t>& idx, int64_t split_depth) {
        const int64_t m = static_cast<int64_t>(idx.size());
        s_.resize(m);
        yl_.resize(m);
        for (int64_t i = 0; i < m; ++i) {
            s_[i] = scores_[idx[i]];
            yl_[i] = y_[idx[i]];
        }
        std::vector<double> zero(static_cast<size_t>(m), 0.0);
        const double baseline = twice_nll(zero);
        std::vector<int64_t> all_rows(static_cast<size_t>(m));
        std::iota(all_rows.begin(), all_rows.end(), int64_t{0});

        Candidate best = make_candidate(CON, baseline, all_rows, nullptr, 0, nullptr, -1, kNaN, kNaN, kNaN);
        if (!best.valid) return Candidate();

        bool one_class = true;
        for (int64_t i = 1; i < m; ++i)
            if (yl_[i] != yl_[0]) { one_class = false; break; }
        if (one_class) return best.delta < 0.0 ? best : Candidate();

        std::vector<int64_t> usable;
        for (int64_t f = 0; f < p_; ++f) {
            const double first = x(idx[0], f);
            for (int64_t i = 1; i < m; ++i)
                if (x(idx[i], f) != first) { usable.push_back(f); break; }
        }
        if (usable.empty()) return best.delta < 0.0 ? best : Candidate();

        int64_t limit = prm_.max_features_node < 0 ? p_ : prm_.max_features_node;
        limit = std::min<int64_t>(limit, static_cast<int64_t>(usable.size()));
        std::vector<int64_t> considered(static_cast<size_t>(limit));
        cb_(static_cast<int64_t>(usable.size()), usable.data(), limit, considered.data());

        const bool can_split = split_depth < prm_.max_depth;
        Candidate best_split;
        const double l0 = prm_.lambda0, l1 = prm_.lambda1;

        std::vector<double> g, h;
        std::vector<Approx> pool;
        double g_total = 0.0, h_total = 0.0;
        if (prm_.newton) {
            g.resize(m);
            h.resize(m);
            for (int64_t i = 0; i < m; ++i) {
                const double pr = expit(s_[i]);
                g[i] = pr - yl_[i];
                h[i] = pr * (1.0 - pr);
            }
            g_total = np_sum(g);
            h_total = np_sum(h);
        }

        FeatureData fd;
        for (int64_t feature : considered) {
            load_feature(idx, feature, fd, can_split);
            const bool has_z = fd.st.ok;
            const double* z = has_z ? fd.st.z.data() : nullptr;

            if (has_z && allow(LIN) && prm_.newton) {
                // _approx_linear_candidate
                double Gz = 0.0, b = 0.0, dd = 0.0;
                for (int64_t i = 0; i < m; ++i) {
                    Gz += g[i] * z[i];
                    b += h[i] * z[i];
                    dd += h[i] * (z[i] * z[i]);
                }
                const double G = g_total, a = h_total + l0, d = dd + l1;
                const double gain = (d * G * G - 2.0 * b * G * Gz + a * Gz * Gz) / (a * d - b * b);
                pool.push_back({-gain + complexity_penalty(LIN, m), LIN, feature, kNaN});
                ++n_approx_candidates;
            } else if (has_z && allow(LIN)) {
                better(best, make_candidate(LIN, baseline, all_rows, nullptr, 0, z, feature, kNaN,
                                            fd.st.mean, fd.st.scale));
            }

            if (!can_split) continue;

            const std::vector<double>& v = fd.values;
            const std::vector<int64_t>& order = fd.order;

            if (prm_.newton) {
                // _approx_split_candidates: cumulative sums over the sorted feature.
                double cg = 0, ch = 0, cgz = 0, chz = 0, chzz = 0;
                std::vector<int64_t> lefts;
                std::vector<double> GL, HL, GzL, HzL, HzzL, thr;
                for (int64_t k = 0; k + 1 < m; ++k) {
                    const int64_t i = order[k];
                    cg += g[i];
                    ch += h[i];
                    if (has_z) {
                        cgz += g[i] * z[i];
                        chz += h[i] * z[i];
                        chzz += h[i] * z[i] * z[i];
                    }
                    const int64_t left_count = k + 1;
                    if (!(v[order[k]] < v[order[k + 1]])) continue;
                    if (left_count < prm_.min_samples_leaf || m - left_count < prm_.min_samples_leaf) continue;
                    lefts.push_back(left_count);
                    GL.push_back(cg); HL.push_back(ch);
                    GzL.push_back(cgz); HzL.push_back(chz); HzzL.push_back(chzz);
                    thr.push_back(v[order[k]]);
                }
                if (lefts.empty()) continue;
                // g.sum() / h.sum() of the SORTED vectors (as in tree.py)
                std::vector<double> gs(m), hs(m);
                for (int64_t k = 0; k < m; ++k) { gs[k] = g[order[k]]; hs[k] = h[order[k]]; }
                const double g_sorted_total = np_sum(gs), h_sorted_total = np_sum(hs);
                // totals of the cumulative z-sums (cumsum[-1])
                double tgz = cgz, thz = chz, thzz = chzz;
                if (has_z) {
                    const int64_t i = order[m - 1];
                    tgz += g[i] * z[i];
                    thz += h[i] * z[i];
                    thzz += h[i] * z[i] * z[i];
                }
                const double pen_pcon = complexity_penalty(PCON, m);
                const double pen_plogit = complexity_penalty(PLOGIT, m);
                const size_t T = lefts.size();
                if (allow(PCON)) {
                    for (size_t t = 0; t < T; ++t) {
                        const double GR = g_sorted_total - GL[t], HR = h_sorted_total - HL[t];
                        const double gain = GL[t] * GL[t] / (HL[t] + l0) + GR * GR / (HR + l0);
                        pool.push_back({-gain + pen_pcon, PCON, feature, thr[t]});
                    }
                    n_approx_candidates += static_cast<int64_t>(T);
                }
                if (has_z && allow(PLOGIT)) {
                    for (size_t t = 0; t < T; ++t) {
                        const double GR = g_sorted_total - GL[t], HR = h_sorted_total - HL[t];
                        const double sides[2][5] = {
                            {GL[t], HL[t], GzL[t], HzL[t], HzzL[t]},
                            {GR, HR, tgz - GzL[t], thz - HzL[t], thzz - HzzL[t]}};
                        double gain = 0.0;
                        for (const auto& sd : sides) {
                            const double G = sd[0], H = sd[1], Gz = sd[2], Hz = sd[3], Hzz = sd[4];
                            const double a = H + l0, b = Hz, d = Hzz + l1;
                            const double det = a * d - b * b;
                            gain += (d * G * G - 2.0 * b * G * Gz + a * Gz * Gz) / det;
                        }
                        pool.push_back({-gain + pen_plogit, PLOGIT, feature, thr[t]});
                    }
                    n_approx_candidates += static_cast<int64_t>(T);
                }
                continue;
            }

            // Exact search over every admissible threshold.
            for (int64_t k = 0; k + 1 < m; ++k) {
                if (!(v[order[k]] < v[order[k + 1]])) continue;
                const int64_t left_count = k + 1;
                if (left_count < prm_.min_samples_leaf || m - left_count < prm_.min_samples_leaf) continue;
                const double threshold = v[order[k]];
                if (allow(PCON)) {
                    Candidate cand = make_candidate(PCON, baseline, all_rows, order.data(), left_count,
                                                    nullptr, feature, threshold, kNaN, kNaN);
                    better_split(best_split, cand);
                    better(best, cand);
                }
                if (has_z && allow(PLOGIT)) {
                    Candidate cand;
                    cand = make_candidate(PLOGIT, baseline, all_rows, order.data(), left_count, z,
                                          feature, threshold, fd.st.mean, fd.st.scale);
                    better_split(best_split, cand);
                    better(best, cand);
                }
            }
        }

        if (prm_.newton) {
            // _refit_top_candidates: top_k per kind, stable sort by approx delta.
            for (int32_t kind : {LIN, PCON, PLOGIT}) {
                std::vector<Approx> sub;
                for (const Approx& e : pool)
                    if (e.kind == kind) sub.push_back(e);
                const bool keyed = prm_.tie_tol > 0.0;
                std::stable_sort(sub.begin(), sub.end(), [keyed](const Approx& a, const Approx& b) {
                    const double da = std::isnan(a.delta) ? kInf : a.delta;
                    const double db = std::isnan(b.delta) ? kInf : b.delta;
                    if (da != db || !keyed) return da < db;
                    if (a.feature != b.feature) return a.feature < b.feature;
                    const double ta = std::isnan(a.threshold) ? -kInf : a.threshold;
                    const double tb = std::isnan(b.threshold) ? -kInf : b.threshold;
                    return ta < tb;
                });
                const size_t take = std::min<size_t>(sub.size(), static_cast<size_t>(prm_.top_k));
                for (size_t r = 0; r < take; ++r) {
                    const Approx& e = sub[r];
                    load_feature(idx, e.feature, fd, kind != LIN);
                    Candidate cand;
                    if (kind == LIN) {
                        cand = make_candidate(LIN, baseline, all_rows, nullptr, 0, fd.st.z.data(),
                                              e.feature, kNaN, fd.st.mean, fd.st.scale);
                    } else {
                        // rows with value <= threshold come first in the sorted order
                        int64_t left_count = 0;
                        while (left_count < m && fd.values[fd.order[left_count]] <= e.threshold) ++left_count;
                        if (kind == PCON)
                            cand = make_candidate(PCON, baseline, all_rows, fd.order.data(), left_count,
                                                  nullptr, e.feature, e.threshold, kNaN, kNaN);
                        else
                            cand = make_candidate(PLOGIT, baseline, all_rows, fd.order.data(), left_count,
                                                  fd.st.z.data(), e.feature, e.threshold, fd.st.mean,
                                                  fd.st.scale);
                    }
                    if (!cand.valid) continue;
                    if (cand.kind == PCON || cand.kind == PLOGIT) better_split(best_split, cand);
                    better(best, cand);
                }
            }
        }

        Candidate accepted = (best.valid && best.delta < 0.0) ? best : Candidate();
        if (best_split.valid && split_depth < prm_.forced_split_depth &&
            (!accepted.valid || accepted.kind == CON))
            return best_split;
        return accepted;
    }

    // PILOTClassifier._grow; returns the index of the created node.
    int64_t grow(const std::vector<int64_t>& idx, int64_t split_depth, int64_t model_depth) {
        const int64_t self = static_cast<int64_t>(nodes.size());
        nodes.emplace_back();
        if (model_depth >= prm_.max_model_depth) return self;
        if (static_cast<int64_t>(idx.size()) < prm_.min_samples_fit) return self;

        bool one_class = true;
        for (size_t i = 1; i < idx.size(); ++i)
            if (y_[idx[i]] != y_[idx[0]]) { one_class = false; break; }

        const Candidate c = best_candidate(idx, split_depth);
        if (!c.valid) return self;

        // Apply the correction to the node's training scores.
        const int64_t m = static_cast<int64_t>(idx.size());
        FeatureData fd;
        if (c.kind == LIN || c.kind == PLOGIT) load_feature(idx, c.feature, fd, false);
        for (int64_t i = 0; i < m; ++i) {
            double corr;
            switch (c.kind) {
                case CON: corr = c.coef[0]; break;
                case LIN: corr = c.coef[0] + c.coef[1] * fd.st.z[i]; break;
                case PCON: corr = (x(idx[i], c.feature) <= c.threshold) ? c.coef[0] : c.coef[1]; break;
                default:
                    corr = (x(idx[i], c.feature) <= c.threshold) ? c.coef[0] + c.coef[1] * fd.st.z[i]
                                                                 : c.coef[2] + c.coef[3] * fd.st.z[i];
            }
            scores_[idx[i]] += corr;
        }

        Node& node = nodes[self];
        node.kind = c.kind;
        node.feature = c.feature;
        node.threshold = c.threshold;
        node.mean = c.mean;
        node.scale = c.scale;
        std::memcpy(node.coef, c.coef, sizeof(c.coef));

        if (c.kind == CON || one_class) return self;
        if (c.kind == LIN) {
            const int64_t child = grow(idx, split_depth, model_depth + 1);
            nodes[self].left = child;
            return self;
        }
        std::vector<int64_t> left, right;
        for (int64_t i : idx) (x(i, c.feature) <= c.threshold ? left : right).push_back(i);
        const int64_t l = grow(left, split_depth + 1, model_depth + 1);
        nodes[self].left = l;
        const int64_t r = grow(right, split_depth + 1, model_depth + 1);
        nodes[self].right = r;
        return self;
    }
};

}  // namespace

// ---------------------------------------------------------------- C ABI --

PILOT_EXPORT int32_t pilot_cls_abi_version() { return 1; }

PILOT_EXPORT void* pilot_cls_fit_v2(const double* X, const double* y, int64_t n, int64_t p,
                                    double lambda0, double lambda1, double alpha,
                                    int64_t max_depth, int64_t max_model_depth,
                                    int64_t min_samples_fit, int64_t min_samples_leaf,
                                    int64_t max_features_node, int32_t newton, int64_t top_k,
                                    int64_t forced_split_depth, double initial_score,
                                    choose_cb cb, int32_t kind_mask, double tie_tol);

// Same as pilot_cls_fit, with a bit mask of the allowed node types (bit k = Kind k; con is
// always allowed). Added for the node-type ablation; pilot_cls_fit uses the full mask.
PILOT_EXPORT void* pilot_cls_fit_masked(const double* X, const double* y, int64_t n, int64_t p,
                                        double lambda0, double lambda1, double alpha,
                                        int64_t max_depth, int64_t max_model_depth,
                                        int64_t min_samples_fit, int64_t min_samples_leaf,
                                        int64_t max_features_node, int32_t newton, int64_t top_k,
                                        int64_t forced_split_depth, double initial_score,
                                        choose_cb cb, int32_t kind_mask) {
    return pilot_cls_fit_v2(X, y, n, p, lambda0, lambda1, alpha, max_depth, max_model_depth,
                            min_samples_fit, min_samples_leaf, max_features_node, newton, top_k,
                            forced_split_depth, initial_score, cb, kind_mask, 0.0);
}

// Same as pilot_cls_fit_masked, plus the relative tie tolerance (0 = original rule).
PILOT_EXPORT void* pilot_cls_fit_v2(const double* X, const double* y, int64_t n, int64_t p,
                                    double lambda0, double lambda1, double alpha,
                                    int64_t max_depth, int64_t max_model_depth,
                                    int64_t min_samples_fit, int64_t min_samples_leaf,
                                    int64_t max_features_node, int32_t newton, int64_t top_k,
                                    int64_t forced_split_depth, double initial_score,
                                    choose_cb cb, int32_t kind_mask, double tie_tol) {
    try {
        Params prm{lambda0, lambda1, alpha, max_depth, max_model_depth, min_samples_fit,
                   min_samples_leaf, max_features_node, newton, top_k, forced_split_depth};
        prm.kind_mask = kind_mask | (1 << CON);
        prm.tie_tol = tie_tol;
        auto tree = std::make_unique<Tree>(X, y, n, p, prm, initial_score, cb);
        tree->fit();
        return tree.release();
    } catch (...) {
        return nullptr;
    }
}

// X: column-major (n x p), y: 0/1 doubles. Returns an opaque handle or null.
PILOT_EXPORT void* pilot_cls_fit(const double* X, const double* y, int64_t n, int64_t p,
                                 double lambda0, double lambda1, double alpha, int64_t max_depth,
                                 int64_t max_model_depth, int64_t min_samples_fit,
                                 int64_t min_samples_leaf, int64_t max_features_node,
                                 int32_t newton, int64_t top_k, int64_t forced_split_depth,
                                 double initial_score, choose_cb cb) {
    return pilot_cls_fit_masked(X, y, n, p, lambda0, lambda1, alpha, max_depth, max_model_depth,
                                min_samples_fit, min_samples_leaf, max_features_node, newton,
                                top_k, forced_split_depth, initial_score, cb,
                                (1 << CON) | (1 << LIN) | (1 << PCON) | (1 << PLOGIT));
}

PILOT_EXPORT int64_t pilot_cls_n_nodes(void* handle) {
    return static_cast<int64_t>(static_cast<Tree*>(handle)->nodes.size());
}

PILOT_EXPORT void pilot_cls_export(void* handle, int32_t* kind, int64_t* feature, double* threshold,
                                   double* mean, double* scale, double* coef, int64_t* left,
                                   int64_t* right, double* scores, int64_t* stats) {
    const Tree* t = static_cast<Tree*>(handle);
    for (size_t i = 0; i < t->nodes.size(); ++i) {
        const Node& nd = t->nodes[i];
        kind[i] = nd.kind;
        feature[i] = nd.feature;
        threshold[i] = nd.threshold;
        mean[i] = nd.mean;
        scale[i] = nd.scale;
        for (int j = 0; j < 4; ++j) coef[4 * i + j] = nd.coef[j];
        left[i] = nd.left;
        right[i] = nd.right;
    }
    std::copy(t->scores_.begin(), t->scores_.end(), scores);
    stats[0] = t->n_exact_fits;
    stats[1] = t->n_approx_candidates;
    stats[2] = t->n_nonconverged;
}

PILOT_EXPORT void pilot_cls_free(void* handle) { delete static_cast<Tree*>(handle); }

// Positive-class probabilities for row-major X (n x p); same rules as
// PILOTClassifier.predict_proba.
PILOT_EXPORT void pilot_cls_predict(const int32_t* kind, const int64_t* feature, const double* threshold,
                                    const double* mean, const double* scale, const double* coef,
                                    const int64_t* left, const int64_t* right, const double* X,
                                    int64_t n, int64_t p, double initial_score, double* out) {
    for (int64_t r = 0; r < n; ++r) {
        const double* row = X + r * p;
        double score = initial_score;
        int64_t node = 0;
        while (kind[node] != TERMINAL) {
            const double* c = coef + 4 * node;
            const int32_t k = kind[node];
            if (k == CON) {
                score += c[0];
                break;
            }
            const double v = row[feature[node]];
            if (k == LIN) {
                score += c[0] + c[1] * ((v - mean[node]) / scale[node]);
                node = left[node];
                continue;
            }
            const bool is_left = v <= threshold[node];
            if (k == PCON) {
                score += c[is_left ? 0 : 1];
            } else {
                const int off = is_left ? 0 : 2;
                score += c[off] + c[off + 1] * ((v - mean[node]) / scale[node]);
            }
            node = is_left ? left[node] : right[node];
        }
        out[r] = expit(score);
    }
}
