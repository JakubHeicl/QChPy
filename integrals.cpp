#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace py = pybind11;

namespace {

using i64 = std::int64_t;

constexpr double kPi = 3.141592653589793238462643383279502884;

inline std::size_t eri_index(std::size_t i, std::size_t j, std::size_t k, std::size_t l, std::size_t n) {
    return (((i * n + j) * n + k) * n + l);
}

inline std::size_t pair_index(std::size_t a, std::size_t b) {
    return a * (a + 1) / 2 + b;
}

inline double squared_distance(const double* a, const double* b) {
    const double dx = a[0] - b[0];
    const double dy = a[1] - b[1];
    const double dz = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz;
}

inline double squared_distance(const std::array<double, 3>& a, const std::array<double, 3>& b) {
    const double dx = a[0] - b[0];
    const double dy = a[1] - b[1];
    const double dz = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz;
}

double double_factorial(int n) {
    if (n <= 0) {
        return 1.0;
    }
    double out = 1.0;
    for (int k = n; k > 0; k -= 2) {
        out *= static_cast<double>(k);
    }
    return out;
}

double primitive_norm(double alpha, int lx, int ly, int lz) {
    const double denom = double_factorial(2 * lx - 1) * double_factorial(2 * ly - 1) * double_factorial(2 * lz - 1);
    const double pref = std::pow(2.0 * alpha / kPi, 0.75);
    const double ang_part = std::pow(4.0 * alpha, 0.5 * static_cast<double>(lx + ly + lz)) / std::sqrt(denom);
    return pref * ang_part;
}

double boys_function(int n, double x, double eps = 1e-12) {
    if (x < 0.0) {
        x = 0.0;
    }

    if (x < eps) {
        const double nd = static_cast<double>(n);
        return 1.0 / (2.0 * nd + 1.0) - x / (2.0 * nd + 3.0) + x * x / (2.0 * (2.0 * nd + 5.0))
               - x * x * x / (6.0 * (2.0 * nd + 7.0));
    }

    const double sqrt_x = std::sqrt(x);
    double f = 0.5 * std::sqrt(kPi / x) * std::erf(sqrt_x);

    for (int m = 0; m < n; ++m) {
        f = ((2.0 * static_cast<double>(m) + 1.0) * f - std::exp(-x)) / (2.0 * x);
    }

    return f;
}

void product_ab(double alpha_a,
                const double* center_a,
                double alpha_b,
                const double* center_b,
                double& p,
                double& mu,
                double& rab2,
                std::array<double, 3>& P) {
    p = alpha_a + alpha_b;
    mu = alpha_a * alpha_b / p;
    rab2 = squared_distance(center_a, center_b);
    P[0] = (alpha_a * center_a[0] + alpha_b * center_b[0]) / p;
    P[1] = (alpha_a * center_a[1] + alpha_b * center_b[1]) / p;
    P[2] = (alpha_a * center_a[2] + alpha_b * center_b[2]) / p;
}

double s1d(int i, int j, double mu, double p, double Ai, double Bi, double Pi) {
    if (i < 0 || j < 0) {
        return 0.0;
    }
    if (i == 0 && j == 0) {
        return std::sqrt(kPi / p) * std::exp(-mu * (Ai - Bi) * (Ai - Bi));
    }
    if (i > 0) {
        return (Pi - Ai) * s1d(i - 1, j, mu, p, Ai, Bi, Pi) + (static_cast<double>(i - 1) * s1d(i - 2, j, mu, p, Ai, Bi, Pi))
                   / (2.0 * p)
               + (static_cast<double>(j) * s1d(i - 1, j - 1, mu, p, Ai, Bi, Pi)) / (2.0 * p);
    }
    return (Pi - Bi) * s1d(i, j - 1, mu, p, Ai, Bi, Pi) + (static_cast<double>(i) * s1d(i - 1, j - 1, mu, p, Ai, Bi, Pi))
               / (2.0 * p)
           + (static_cast<double>(j - 1) * s1d(i, j - 2, mu, p, Ai, Bi, Pi)) / (2.0 * p);
}

double overlap_pgto(double alpha_a,
                    double norm_a,
                    const double* center_a,
                    const i64* ang_a,
                    double alpha_b,
                    double norm_b,
                    const double* center_b,
                    const i64* ang_b) {
    double p = 0.0;
    double mu = 0.0;
    double rab2 = 0.0;
    std::array<double, 3> P{};
    product_ab(alpha_a, center_a, alpha_b, center_b, p, mu, rab2, P);

    const int i = static_cast<int>(ang_a[0]);
    const int k = static_cast<int>(ang_a[1]);
    const int m = static_cast<int>(ang_a[2]);

    const int j = static_cast<int>(ang_b[0]);
    const int l = static_cast<int>(ang_b[1]);
    const int n = static_cast<int>(ang_b[2]);

    const double Sij = s1d(i, j, mu, p, center_a[0], center_b[0], P[0]);
    const double Skl = s1d(k, l, mu, p, center_a[1], center_b[1], P[1]);
    const double Smn = s1d(m, n, mu, p, center_a[2], center_b[2], P[2]);

    return Sij * Skl * Smn * norm_a * norm_b;
}

struct Theta2EKey {
    int N;
    int ix;
    int jx;
    int kx;
    int lx;
    int iy;
    int jy;
    int ky;
    int ly;
    int iz;
    int jz;
    int kz;
    int lz;

    bool operator==(const Theta2EKey& other) const noexcept {
        return N == other.N && ix == other.ix && jx == other.jx && kx == other.kx && lx == other.lx && iy == other.iy
               && jy == other.jy && ky == other.ky && ly == other.ly && iz == other.iz && jz == other.jz && kz == other.kz
               && lz == other.lz;
    }
};


struct Theta2EKeyHash {
    std::size_t operator()(const Theta2EKey& key) const noexcept {
        std::size_t seed = 0;
        auto mix = [&seed](int value) {
            const std::size_t x = static_cast<std::size_t>(static_cast<std::uint32_t>(value));
            seed ^= x + 0x9e3779b97f4a7c15ULL + (seed << 6U) + (seed >> 2U);
        };

        mix(key.N);
        mix(key.ix);
        mix(key.jx);
        mix(key.kx);
        mix(key.lx);
        mix(key.iy);
        mix(key.jy);
        mix(key.ky);
        mix(key.ly);
        mix(key.iz);
        mix(key.jz);
        mix(key.kz);
        mix(key.lz);

        return seed;
    }
};

struct TwoElectronTheta {
    double base_pref;
    double boys_arg;
    double alpha;
    double p;
    double q;
    double XPA;
    double YPA;
    double ZPA;
    double XPB;
    double YPB;
    double ZPB;
    double XQC;
    double YQC;
    double ZQC;
    double XQD;
    double YQD;
    double ZQD;
    double XPQ;
    double YPQ;
    double ZPQ;

    std::unordered_map<Theta2EKey, double, Theta2EKeyHash> cache;

    double theta(int N, int ix, int jx, int kx, int lx, int iy, int jy, int ky, int ly, int iz, int jz, int kz, int lz) {
        const Theta2EKey key{N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz};
        const auto it = cache.find(key);
        if (it != cache.end()) {
            return it->second;
        }

        double result = 0.0;

        if (std::min({ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz}) < 0) {
            result = 0.0;
        } else if (ix == 0 && jx == 0 && kx == 0 && lx == 0 && iy == 0 && jy == 0 && ky == 0 && ly == 0 && iz == 0
                   && jz == 0 && kz == 0 && lz == 0) {
            result = base_pref * boys_function(N, boys_arg);
        } else if (ix > 0) {
            const int ixm = ix - 1;
            result = XPA * theta(N, ixm, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)
                     - alpha * XPQ * theta(N + 1, ixm, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) / p
                     + static_cast<double>(ixm)
                           * (theta(N, ixm - 1, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)
                              - alpha * theta(N + 1, ixm - 1, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) / p)
                           / (2.0 * p)
                     + static_cast<double>(jx)
                           * (theta(N, ixm, jx - 1, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)
                              - alpha * theta(N + 1, ixm, jx - 1, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) / p)
                           / (2.0 * p)
                     + static_cast<double>(kx) * theta(N + 1, ixm, jx, kx - 1, lx, iy, jy, ky, ly, iz, jz, kz, lz)
                           / (2.0 * (p + q))
                     + static_cast<double>(lx) * theta(N + 1, ixm, jx, kx, lx - 1, iy, jy, ky, ly, iz, jz, kz, lz)
                           / (2.0 * (p + q));
        } else if (jx > 0) {
            const int jxm = jx - 1;
            result = XPB * theta(N, ix, jxm, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)
                     - alpha * XPQ * theta(N + 1, ix, jxm, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) / p
                     + static_cast<double>(ix)
                           * (theta(N, ix - 1, jxm, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)
                              - alpha * theta(N + 1, ix - 1, jxm, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) / p)
                           / (2.0 * p)
                     + static_cast<double>(jxm)
                           * (theta(N, ix, jxm - 1, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)
                              - alpha * theta(N + 1, ix, jxm - 1, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) / p)
                           / (2.0 * p)
                     + static_cast<double>(kx) * theta(N + 1, ix, jxm, kx - 1, lx, iy, jy, ky, ly, iz, jz, kz, lz)
                           / (2.0 * (p + q))
                     + static_cast<double>(lx) * theta(N + 1, ix, jxm, kx, lx - 1, iy, jy, ky, ly, iz, jz, kz, lz)
                           / (2.0 * (p + q));
        } else if (kx > 0) {
            const int kxm = kx - 1;
            result = XQC * theta(N, ix, jx, kxm, lx, iy, jy, ky, ly, iz, jz, kz, lz)
                     + alpha * XPQ * theta(N + 1, ix, jx, kxm, lx, iy, jy, ky, ly, iz, jz, kz, lz) / q
                     + static_cast<double>(kxm)
                           * (theta(N, ix, jx, kxm - 1, lx, iy, jy, ky, ly, iz, jz, kz, lz)
                              - alpha * theta(N + 1, ix, jx, kxm - 1, lx, iy, jy, ky, ly, iz, jz, kz, lz) / q)
                           / (2.0 * q)
                     + static_cast<double>(lx)
                           * (theta(N, ix, jx, kxm, lx - 1, iy, jy, ky, ly, iz, jz, kz, lz)
                              - alpha * theta(N + 1, ix, jx, kxm, lx - 1, iy, jy, ky, ly, iz, jz, kz, lz) / q)
                           / (2.0 * q)
                     + static_cast<double>(ix) * theta(N + 1, ix - 1, jx, kxm, lx, iy, jy, ky, ly, iz, jz, kz, lz)
                           / (2.0 * (p + q))
                     + static_cast<double>(jx) * theta(N + 1, ix, jx - 1, kxm, lx, iy, jy, ky, ly, iz, jz, kz, lz)
                           / (2.0 * (p + q));
        } else if (lx > 0) {
            const int lxm = lx - 1;
            result = XQD * theta(N, ix, jx, kx, lxm, iy, jy, ky, ly, iz, jz, kz, lz)
                     + alpha * XPQ * theta(N + 1, ix, jx, kx, lxm, iy, jy, ky, ly, iz, jz, kz, lz) / q
                     + static_cast<double>(kx)
                           * (theta(N, ix, jx, kx - 1, lxm, iy, jy, ky, ly, iz, jz, kz, lz)
                              - alpha * theta(N + 1, ix, jx, kx - 1, lxm, iy, jy, ky, ly, iz, jz, kz, lz) / q)
                           / (2.0 * q)
                     + static_cast<double>(lxm)
                           * (theta(N, ix, jx, kx, lxm - 1, iy, jy, ky, ly, iz, jz, kz, lz)
                              - alpha * theta(N + 1, ix, jx, kx, lxm - 1, iy, jy, ky, ly, iz, jz, kz, lz) / q)
                           / (2.0 * q)
                     + static_cast<double>(ix) * theta(N + 1, ix - 1, jx, kx, lxm, iy, jy, ky, ly, iz, jz, kz, lz)
                           / (2.0 * (p + q))
                     + static_cast<double>(jx) * theta(N + 1, ix, jx - 1, kx, lxm, iy, jy, ky, ly, iz, jz, kz, lz)
                           / (2.0 * (p + q));
        } else if (iy > 0) {
            const int iym = iy - 1;
            result = YPA * theta(N, ix, jx, kx, lx, iym, jy, ky, ly, iz, jz, kz, lz)
                     - alpha * YPQ * theta(N + 1, ix, jx, kx, lx, iym, jy, ky, ly, iz, jz, kz, lz) / p
                     + static_cast<double>(iym)
                           * (theta(N, ix, jx, kx, lx, iym - 1, jy, ky, ly, iz, jz, kz, lz)
                              - alpha * theta(N + 1, ix, jx, kx, lx, iym - 1, jy, ky, ly, iz, jz, kz, lz) / p)
                           / (2.0 * p)
                     + static_cast<double>(jy)
                           * (theta(N, ix, jx, kx, lx, iym, jy - 1, ky, ly, iz, jz, kz, lz)
                              - alpha * theta(N + 1, ix, jx, kx, lx, iym, jy - 1, ky, ly, iz, jz, kz, lz) / p)
                           / (2.0 * p)
                     + static_cast<double>(ky) * theta(N + 1, ix, jx, kx, lx, iym, jy, ky - 1, ly, iz, jz, kz, lz)
                           / (2.0 * (p + q))
                     + static_cast<double>(ly) * theta(N + 1, ix, jx, kx, lx, iym, jy, ky, ly - 1, iz, jz, kz, lz)
                           / (2.0 * (p + q));
        } else if (jy > 0) {
            const int jym = jy - 1;
            result = YPB * theta(N, ix, jx, kx, lx, iy, jym, ky, ly, iz, jz, kz, lz)
                     - alpha * YPQ * theta(N + 1, ix, jx, kx, lx, iy, jym, ky, ly, iz, jz, kz, lz) / p
                     + static_cast<double>(iy)
                           * (theta(N, ix, jx, kx, lx, iy - 1, jym, ky, ly, iz, jz, kz, lz)
                              - alpha * theta(N + 1, ix, jx, kx, lx, iy - 1, jym, ky, ly, iz, jz, kz, lz) / p)
                           / (2.0 * p)
                     + static_cast<double>(jym)
                           * (theta(N, ix, jx, kx, lx, iy, jym - 1, ky, ly, iz, jz, kz, lz)
                              - alpha * theta(N + 1, ix, jx, kx, lx, iy, jym - 1, ky, ly, iz, jz, kz, lz) / p)
                           / (2.0 * p)
                     + static_cast<double>(ky) * theta(N + 1, ix, jx, kx, lx, iy, jym, ky - 1, ly, iz, jz, kz, lz)
                           / (2.0 * (p + q))
                     + static_cast<double>(ly) * theta(N + 1, ix, jx, kx, lx, iy, jym, ky, ly - 1, iz, jz, kz, lz)
                           / (2.0 * (p + q));
        } else if (ky > 0) {
            const int kym = ky - 1;
            result = YQC * theta(N, ix, jx, kx, lx, iy, jy, kym, ly, iz, jz, kz, lz)
                     + alpha * YPQ * theta(N + 1, ix, jx, kx, lx, iy, jy, kym, ly, iz, jz, kz, lz) / q
                     + static_cast<double>(kym)
                           * (theta(N, ix, jx, kx, lx, iy, jy, kym - 1, ly, iz, jz, kz, lz)
                              - alpha * theta(N + 1, ix, jx, kx, lx, iy, jy, kym - 1, ly, iz, jz, kz, lz) / q)
                           / (2.0 * q)
                     + static_cast<double>(ly)
                           * (theta(N, ix, jx, kx, lx, iy, jy, kym, ly - 1, iz, jz, kz, lz)
                              - alpha * theta(N + 1, ix, jx, kx, lx, iy, jy, kym, ly - 1, iz, jz, kz, lz) / q)
                           / (2.0 * q)
                     + static_cast<double>(iy) * theta(N + 1, ix, jx, kx, lx, iy - 1, jy, kym, ly, iz, jz, kz, lz)
                           / (2.0 * (p + q))
                     + static_cast<double>(jy) * theta(N + 1, ix, jx, kx, lx, iy, jy - 1, kym, ly, iz, jz, kz, lz)
                           / (2.0 * (p + q));
        } else if (ly > 0) {
            const int lym = ly - 1;
            result = YQD * theta(N, ix, jx, kx, lx, iy, jy, ky, lym, iz, jz, kz, lz)
                     + alpha * YPQ * theta(N + 1, ix, jx, kx, lx, iy, jy, ky, lym, iz, jz, kz, lz) / q
                     + static_cast<double>(ky)
                           * (theta(N, ix, jx, kx, lx, iy, jy, ky - 1, lym, iz, jz, kz, lz)
                              - alpha * theta(N + 1, ix, jx, kx, lx, iy, jy, ky - 1, lym, iz, jz, kz, lz) / q)
                           / (2.0 * q)
                     + static_cast<double>(lym)
                           * (theta(N, ix, jx, kx, lx, iy, jy, ky, lym - 1, iz, jz, kz, lz)
                              - alpha * theta(N + 1, ix, jx, kx, lx, iy, jy, ky, lym - 1, iz, jz, kz, lz) / q)
                           / (2.0 * q)
                     + static_cast<double>(iy) * theta(N + 1, ix, jx, kx, lx, iy - 1, jy, ky, lym, iz, jz, kz, lz)
                           / (2.0 * (p + q))
                     + static_cast<double>(jy) * theta(N + 1, ix, jx, kx, lx, iy, jy - 1, ky, lym, iz, jz, kz, lz)
                           / (2.0 * (p + q));
        } else if (iz > 0) {
            const int izm = iz - 1;
            result = ZPA * theta(N, ix, jx, kx, lx, iy, jy, ky, ly, izm, jz, kz, lz)
                     - alpha * ZPQ * theta(N + 1, ix, jx, kx, lx, iy, jy, ky, ly, izm, jz, kz, lz) / p
                     + static_cast<double>(izm)
                           * (theta(N, ix, jx, kx, lx, iy, jy, ky, ly, izm - 1, jz, kz, lz)
                              - alpha * theta(N + 1, ix, jx, kx, lx, iy, jy, ky, ly, izm - 1, jz, kz, lz) / p)
                           / (2.0 * p)
                     + static_cast<double>(jz)
                           * (theta(N, ix, jx, kx, lx, iy, jy, ky, ly, izm, jz - 1, kz, lz)
                              - alpha * theta(N + 1, ix, jx, kx, lx, iy, jy, ky, ly, izm, jz - 1, kz, lz) / p)
                           / (2.0 * p)
                     + static_cast<double>(kz) * theta(N + 1, ix, jx, kx, lx, iy, jy, ky, ly, izm, jz, kz - 1, lz)
                           / (2.0 * (p + q))
                     + static_cast<double>(lz) * theta(N + 1, ix, jx, kx, lx, iy, jy, ky, ly, izm, jz, kz, lz - 1)
                           / (2.0 * (p + q));
        } else if (jz > 0) {
            const int jzm = jz - 1;
            result = ZPB * theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jzm, kz, lz)
                     - alpha * ZPQ * theta(N + 1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jzm, kz, lz) / p
                     + static_cast<double>(iz)
                           * (theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz - 1, jzm, kz, lz)
                              - alpha * theta(N + 1, ix, jx, kx, lx, iy, jy, ky, ly, iz - 1, jzm, kz, lz) / p)
                           / (2.0 * p)
                     + static_cast<double>(jzm)
                           * (theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jzm - 1, kz, lz)
                              - alpha * theta(N + 1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jzm - 1, kz, lz) / p)
                           / (2.0 * p)
                     + static_cast<double>(kz) * theta(N + 1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jzm, kz - 1, lz)
                           / (2.0 * (p + q))
                     + static_cast<double>(lz) * theta(N + 1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jzm, kz, lz - 1)
                           / (2.0 * (p + q));
        } else if (kz > 0) {
            const int kzm = kz - 1;
            result = ZQC * theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kzm, lz)
                     + alpha * ZPQ * theta(N + 1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kzm, lz) / q
                     + static_cast<double>(kzm)
                           * (theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kzm - 1, lz)
                              - alpha * theta(N + 1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kzm - 1, lz) / q)
                           / (2.0 * q)
                     + static_cast<double>(lz)
                           * (theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kzm, lz - 1)
                              - alpha * theta(N + 1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kzm, lz - 1) / q)
                           / (2.0 * q)
                     + static_cast<double>(iz) * theta(N + 1, ix, jx, kx, lx, iy, jy, ky, ly, iz - 1, jz, kzm, lz)
                           / (2.0 * (p + q))
                     + static_cast<double>(jz) * theta(N + 1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz - 1, kzm, lz)
                           / (2.0 * (p + q));
        } else {
            const int lzm = lz - 1;
            result = ZQD * theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lzm)
                     + alpha * ZPQ * theta(N + 1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lzm) / q
                     + static_cast<double>(kz)
                           * (theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz - 1, lzm)
                              - alpha * theta(N + 1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz - 1, lzm) / q)
                           / (2.0 * q)
                     + static_cast<double>(lzm)
                           * (theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lzm - 1)
                              - alpha * theta(N + 1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lzm - 1) / q)
                           / (2.0 * q)
                     + static_cast<double>(iz) * theta(N + 1, ix, jx, kx, lx, iy, jy, ky, ly, iz - 1, jz, kz, lzm)
                           / (2.0 * (p + q))
                     + static_cast<double>(jz) * theta(N + 1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz - 1, kz, lzm)
                           / (2.0 * (p + q));
        }

        cache.emplace(key, result);
        return result;
    }
};

double twoel_pgto(double alpha_a,
                  double norm_a,
                  const double* center_a,
                  const i64* ang_a,
                  double alpha_b,
                  double norm_b,
                  const double* center_b,
                  const i64* ang_b,
                  double alpha_c,
                  double norm_c,
                  const double* center_c,
                  const i64* ang_c,
                  double alpha_d,
                  double norm_d,
                  const double* center_d,
                  const i64* ang_d) {
    double p = 0.0;
    double mu = 0.0;
    double rab2 = 0.0;
    std::array<double, 3> P{};
    product_ab(alpha_a, center_a, alpha_b, center_b, p, mu, rab2, P);

    double q = 0.0;
    double nu = 0.0;
    double rcd2 = 0.0;
    std::array<double, 3> Q{};
    product_ab(alpha_c, center_c, alpha_d, center_d, q, nu, rcd2, Q);

    const double alpha = (p * q) / (p + q);

    const int ix = static_cast<int>(ang_a[0]);
    const int iy = static_cast<int>(ang_a[1]);
    const int iz = static_cast<int>(ang_a[2]);

    const int jx = static_cast<int>(ang_b[0]);
    const int jy = static_cast<int>(ang_b[1]);
    const int jz = static_cast<int>(ang_b[2]);

    const int kx = static_cast<int>(ang_c[0]);
    const int ky = static_cast<int>(ang_c[1]);
    const int kz = static_cast<int>(ang_c[2]);

    const int lx = static_cast<int>(ang_d[0]);
    const int ly = static_cast<int>(ang_d[1]);
    const int lz = static_cast<int>(ang_d[2]);

    const double XPA = P[0] - center_a[0];
    const double YPA = P[1] - center_a[1];
    const double ZPA = P[2] - center_a[2];
    const double XPB = P[0] - center_b[0];
    const double YPB = P[1] - center_b[1];
    const double ZPB = P[2] - center_b[2];
    const double XQC = Q[0] - center_c[0];
    const double YQC = Q[1] - center_c[1];
    const double ZQC = Q[2] - center_c[2];
    const double XQD = Q[0] - center_d[0];
    const double YQD = Q[1] - center_d[1];
    const double ZQD = Q[2] - center_d[2];
    const double XPQ = P[0] - Q[0];
    const double YPQ = P[1] - Q[1];
    const double ZPQ = P[2] - Q[2];

    const double rpq2 = squared_distance(P, Q);
    const double Kab = std::exp(-mu * rab2);
    const double Kcd = std::exp(-nu * rcd2);
    const double pre = (2.0 * std::pow(kPi, 2.5)) / (p * q * std::sqrt(p + q));
    const double base_pref = Kab * Kcd * pre;

    TwoElectronTheta theta_ctx{
        base_pref, alpha * rpq2, alpha, p, q, XPA, YPA, ZPA, XPB, YPB, ZPB, XQC, YQC, ZQC, XQD, YQD, ZQD, XPQ, YPQ, ZPQ};
    theta_ctx.cache.reserve(1024);

    const double value = theta_ctx.theta(0, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz);
    return value * norm_a * norm_b * norm_c * norm_d;
}

double contracted_norm(std::size_t cgto_idx,
                       const double* centers,
                       const i64* angs,
                       const i64* prim_offsets,
                       const i64* prim_counts,
                       const double* prim_alpha,
                       const double* prim_coeff,
                       const std::vector<double>& prim_norm) {
    const std::size_t offset = static_cast<std::size_t>(prim_offsets[cgto_idx]);
    const std::size_t count = static_cast<std::size_t>(prim_counts[cgto_idx]);
    const double* center = centers + 3 * cgto_idx;
    const i64* ang = angs + 3 * cgto_idx;

    double S = 0.0;

    for (std::size_t a = 0; a < count; ++a) {
        const std::size_t pa = offset + a;
        for (std::size_t b = 0; b < count; ++b) {
            const std::size_t pb = offset + b;
            if (pa == pb) {
                S += prim_coeff[pa] * prim_coeff[pb];
            } else {
                S += prim_coeff[pa] * prim_coeff[pb]
                     * overlap_pgto(
                         prim_alpha[pa], prim_norm[pa], center, ang, prim_alpha[pb], prim_norm[pb], center, ang);
            }
        }
    }

    return 1.0 / std::sqrt(S);
}

double twoel_cgto(std::size_t ia,
                  std::size_t ib,
                  std::size_t ic,
                  std::size_t id,
                  const double* centers,
                  const i64* angs,
                  const i64* prim_offsets,
                  const i64* prim_counts,
                  const double* prim_alpha,
                  const double* prim_coeff,
                  const std::vector<double>& prim_norm,
                  const std::vector<double>& cgto_norm) {
    const double* center_a = centers + 3 * ia;
    const double* center_b = centers + 3 * ib;
    const double* center_c = centers + 3 * ic;
    const double* center_d = centers + 3 * id;

    const i64* ang_a = angs + 3 * ia;
    const i64* ang_b = angs + 3 * ib;
    const i64* ang_c = angs + 3 * ic;
    const i64* ang_d = angs + 3 * id;

    const std::size_t off_a = static_cast<std::size_t>(prim_offsets[ia]);
    const std::size_t off_b = static_cast<std::size_t>(prim_offsets[ib]);
    const std::size_t off_c = static_cast<std::size_t>(prim_offsets[ic]);
    const std::size_t off_d = static_cast<std::size_t>(prim_offsets[id]);

    const std::size_t cnt_a = static_cast<std::size_t>(prim_counts[ia]);
    const std::size_t cnt_b = static_cast<std::size_t>(prim_counts[ib]);
    const std::size_t cnt_c = static_cast<std::size_t>(prim_counts[ic]);
    const std::size_t cnt_d = static_cast<std::size_t>(prim_counts[id]);

    double S = 0.0;

    for (std::size_t a = 0; a < cnt_a; ++a) {
        const std::size_t pa = off_a + a;
        for (std::size_t b = 0; b < cnt_b; ++b) {
            const std::size_t pb = off_b + b;
            for (std::size_t c = 0; c < cnt_c; ++c) {
                const std::size_t pc = off_c + c;
                for (std::size_t d = 0; d < cnt_d; ++d) {
                    const std::size_t pd = off_d + d;
                    S += prim_coeff[pa] * prim_coeff[pb] * prim_coeff[pc] * prim_coeff[pd]
                         * twoel_pgto(prim_alpha[pa],
                                      prim_norm[pa],
                                      center_a,
                                      ang_a,
                                      prim_alpha[pb],
                                      prim_norm[pb],
                                      center_b,
                                      ang_b,
                                      prim_alpha[pc],
                                      prim_norm[pc],
                                      center_c,
                                      ang_c,
                                      prim_alpha[pd],
                                      prim_norm[pd],
                                      center_d,
                                      ang_d);
                }
            }
        }
    }

    return S * cgto_norm[ia] * cgto_norm[ib] * cgto_norm[ic] * cgto_norm[id];
}

py::array_t<double> build_eri(py::array_t<double, py::array::c_style | py::array::forcecast> centers_in,
                              py::array_t<i64, py::array::c_style | py::array::forcecast> angs_in,
                              py::array_t<i64, py::array::c_style | py::array::forcecast> prim_offsets_in,
                              py::array_t<i64, py::array::c_style | py::array::forcecast> prim_counts_in,
                              py::array_t<double, py::array::c_style | py::array::forcecast> prim_alpha_in,
                              py::array_t<double, py::array::c_style | py::array::forcecast> prim_coeff_in,
                              double eri_thresh = 1e-10) {
    const auto centers_buf = centers_in.request();
    const auto angs_buf = angs_in.request();
    const auto prim_offsets_buf = prim_offsets_in.request();
    const auto prim_counts_buf = prim_counts_in.request();
    const auto prim_alpha_buf = prim_alpha_in.request();
    const auto prim_coeff_buf = prim_coeff_in.request();

    if (centers_buf.ndim != 2 || centers_buf.shape[1] != 3) {
        throw std::invalid_argument("centers must have shape (n_cgto, 3)");
    }
    if (angs_buf.ndim != 2 || angs_buf.shape[1] != 3) {
        throw std::invalid_argument("angs must have shape (n_cgto, 3)");
    }
    if (prim_offsets_buf.ndim != 1 || prim_counts_buf.ndim != 1) {
        throw std::invalid_argument("prim_offsets and prim_counts must be 1D arrays");
    }
    if (prim_alpha_buf.ndim != 1 || prim_coeff_buf.ndim != 1) {
        throw std::invalid_argument("prim_alpha and prim_coeff must be 1D arrays");
    }

    const std::size_t n_cgto = static_cast<std::size_t>(centers_buf.shape[0]);
    const std::size_t n_prim = static_cast<std::size_t>(prim_alpha_buf.shape[0]);

    if (static_cast<std::size_t>(angs_buf.shape[0]) != n_cgto || static_cast<std::size_t>(prim_offsets_buf.shape[0]) != n_cgto
        || static_cast<std::size_t>(prim_counts_buf.shape[0]) != n_cgto) {
        throw std::invalid_argument("centers, angs, prim_offsets, and prim_counts must agree in their first dimension");
    }
    if (static_cast<std::size_t>(prim_coeff_buf.shape[0]) != n_prim) {
        throw std::invalid_argument("prim_alpha and prim_coeff must have the same length");
    }

    const auto* centers = static_cast<const double*>(centers_buf.ptr);
    const auto* angs = static_cast<const i64*>(angs_buf.ptr);
    const auto* prim_offsets = static_cast<const i64*>(prim_offsets_buf.ptr);
    const auto* prim_counts = static_cast<const i64*>(prim_counts_buf.ptr);
    const auto* prim_alpha = static_cast<const double*>(prim_alpha_buf.ptr);
    const auto* prim_coeff = static_cast<const double*>(prim_coeff_buf.ptr);

    for (std::size_t i = 0; i < n_cgto; ++i) {
        if (prim_offsets[i] < 0 || prim_counts[i] < 0) {
            throw std::invalid_argument("prim_offsets and prim_counts must be non-negative");
        }
        const i64 end = prim_offsets[i] + prim_counts[i];
        if (end < prim_offsets[i] || static_cast<std::size_t>(end) > n_prim) {
            throw std::invalid_argument("primitive slices are out of bounds");
        }
    }

    std::vector<double> prim_norm(n_prim, 0.0);
    for (std::size_t cgto = 0; cgto < n_cgto; ++cgto) {
        const i64* ang = angs + 3 * cgto;
        const int lx = static_cast<int>(ang[0]);
        const int ly = static_cast<int>(ang[1]);
        const int lz = static_cast<int>(ang[2]);

        const std::size_t offset = static_cast<std::size_t>(prim_offsets[cgto]);
        const std::size_t count = static_cast<std::size_t>(prim_counts[cgto]);
        for (std::size_t local = 0; local < count; ++local) {
            const std::size_t p = offset + local;
            prim_norm[p] = primitive_norm(prim_alpha[p], lx, ly, lz);
        }
    }

    std::vector<double> cgto_norm(n_cgto, 0.0);
    for (std::size_t cgto = 0; cgto < n_cgto; ++cgto) {
        cgto_norm[cgto] = contracted_norm(cgto, centers, angs, prim_offsets, prim_counts, prim_alpha, prim_coeff, prim_norm);
    }

    py::array_t<double> eri({static_cast<py::ssize_t>(n_cgto),
                             static_cast<py::ssize_t>(n_cgto),
                             static_cast<py::ssize_t>(n_cgto),
                             static_cast<py::ssize_t>(n_cgto)});

    const std::size_t total = n_cgto * n_cgto * n_cgto * n_cgto;
    auto eri_buf = eri.request();
    auto* eri_data = static_cast<double*>(eri_buf.ptr);
    std::fill(eri_data, eri_data + total, 0.0);

    const std::size_t npair = n_cgto * (n_cgto + 1) / 2;
    std::vector<double> bounds(npair, 0.0);

    for (std::size_t i = 0; i < n_cgto; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            const std::size_t pij = pair_index(i, j);
            bounds[pij] = std::sqrt(std::abs(twoel_cgto(
                i, j, i, j, centers, angs, prim_offsets, prim_counts, prim_alpha, prim_coeff, prim_norm, cgto_norm)));
        }
    }

    for (std::size_t i = 0; i < n_cgto; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            const std::size_t pij = pair_index(i, j);
            for (std::size_t k = 0; k < n_cgto; ++k) {
                for (std::size_t l = 0; l <= k; ++l) {
                    const std::size_t pkl = pair_index(k, l);

                    if (pij < pkl) {
                        continue;
                    }
                    if (bounds[pij] * bounds[pkl] < eri_thresh) {
                        continue;
                    }

                    const double v = twoel_cgto(
                        i, j, k, l, centers, angs, prim_offsets, prim_counts, prim_alpha, prim_coeff, prim_norm, cgto_norm);

                    eri_data[eri_index(i, j, k, l, n_cgto)] = v;
                    eri_data[eri_index(j, i, k, l, n_cgto)] = v;
                    eri_data[eri_index(i, j, l, k, n_cgto)] = v;
                    eri_data[eri_index(j, i, l, k, n_cgto)] = v;
                    eri_data[eri_index(k, l, i, j, n_cgto)] = v;
                    eri_data[eri_index(l, k, i, j, n_cgto)] = v;
                    eri_data[eri_index(k, l, j, i, n_cgto)] = v;
                    eri_data[eri_index(l, k, j, i, n_cgto)] = v;
                }
            }
        }
    }

    return eri;
}

}  // namespace

PYBIND11_MODULE(integrals_cpp, m) {
    m.doc() = "C++ ERI builder mirroring qchpy.integrals.build_eri over flattened CGTO data.";

    m.def("build_eri",
          &build_eri,
          py::arg("centers"),
          py::arg("angs"),
          py::arg("prim_offsets"),
          py::arg("prim_counts"),
          py::arg("prim_alpha"),
          py::arg("prim_coeff"),
          py::arg("eri_thresh") = 1e-10,
          R"pbdoc(
Build the full AO ERI tensor using the same primitive/contracted logic as the
current Python implementation.

Expected inputs mirror the current qchpy basis layout, where each row
corresponds to one current ContractedGaussian / AO function:

- centers:      float64 array of shape (n_cgto, 3)
- angs:         int64   array of shape (n_cgto, 3)
- prim_offsets: int64   array of shape (n_cgto,)
- prim_counts:  int64   array of shape (n_cgto,)
- prim_alpha:   float64 array of shape (n_prim,)
- prim_coeff:   float64 array of shape (n_prim,)

The return value is a float64 array of shape (n_cgto, n_cgto, n_cgto, n_cgto).
)pbdoc");
}
