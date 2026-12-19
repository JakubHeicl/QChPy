#include "integrals.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <boost/math/special_functions/gamma.hpp>
#include <map>
#include <tuple>

namespace py = pybind11;

using NThetaKey = std::tuple<int, int, int, int, int, int, int>;
using EThetaKey = std::tuple<int, int, int, int, int, int, int, int, int, int, int, int, int>;

Vec3 operator-(const Vec3& A, const Vec3& B) {
    Vec3 result{A[0] - B[0], A[1] - B[1], A[2] - B[2]};
    return result;
}

Vec3 operator+(const Vec3& A, const Vec3& B) {
    Vec3 result{A[0] + B[0], A[1] + B[1], A[2] + B[2]};
    return result;
}

Vec3 operator*(const double a, const Vec3& A) {
    Vec3 result{a*A[0], a*A[1], a*A[2]};
    return result;
}

Vec3 operator/(const Vec3& A, const double a) {
    Vec3 result{A[0]/a, A[1]/a, A[2]/a};
    return result;
}

double boys_function(int n, double x, double eps) {
    if(x < 0.0) x = 0.0;

    if(x < eps) {
        double x2 = x*x;
        double x3 = x2*x;
        int n2 = 2*n;

        double absolute = 1.0/(n2 + 1);
        double linear = -x/(n2 + 3);
        double quadratic = x2/(2.0*(n2 + 5));
        double cubic = -x3/(6.0*(n2 + 7));

        return absolute + linear + quadratic + cubic;
    } else {
        double a = n + 0.5;

        double numerator = boost::math::tgamma_lower(a, x);
        double denominator = 2.0 * std::pow(x, a);

        return numerator / denominator;
    }
}

int double_factorial(int n) {
    if(n <= 0) return 1;

    int result = 1;
    int k = n;

    while(k > 1) {
        result *= k;
        k -= 2;
    }

    return result;
}

double primitive_norm(double alpha, int i, int j, int k) {
    int denom = double_factorial(2*i - 1) * double_factorial(2 * j - 1) * double_factorial(2 * k -1);
    double pref = std::pow(2* alpha / M_PI, 0.75);
    double ang_part = std::pow(4 * alpha, (i + j + k) / 2.0) / std::sqrt(denom);

    return pref * ang_part;
}

PrimitiveGaussian::PrimitiveGaussian(double alpha, const Vec3& center, const Ang& ang, double coeff):
    alpha(alpha), center(center), ang(ang), coeff(coeff) {
        norm = primitive_norm(alpha, ang[0], ang[1], ang[2]);
}

void ContractedGaussian::add_primitive(double alpha, double coeff) {
    primitives.emplace_back(alpha, center, ang, coeff);
    norm = compute_norm();
}

double ContractedGaussian::compute_norm() const {
    double S = 0.0;
    for(const PrimitiveGaussian& Ap: primitives) {
        for(const PrimitiveGaussian& Bp: primitives) {
            if(&Ap == &Bp) {
                S += Ap.coeff * Bp.coeff;
            } else {
                S += Ap.coeff * Bp.coeff * overlap_pgto(Ap, Bp);
            }
        }
    }
    return 1.0 / std::sqrt(S);
}

double dot(const Vec3& A, const Vec3& B) {
    return A[0]*B[0] + A[1]*B[1] + A[2]*B[2];
}

ProductResult product(const PrimitiveGaussian& A, const PrimitiveGaussian& B) {
    double p = A.alpha + B.alpha;
    double mu = A.alpha*B.alpha/p;
    Vec3 AB = A.center - B.center;
    double RAB2 = dot(AB, AB);
    Vec3 P = (A.alpha*A.center + B.alpha*B.center)/p;

    ProductResult result{p, mu, RAB2, P};

    return result;
}

double _S1D(int i, int j, double mu, double p, double Ai, double Bi, double Pi) {
    if(i < 0 || j < 0) return 0.0;
    else if(i == 0 && j == 0) {
        return std::sqrt(M_PI/p)*std::exp(-mu*(Ai - Bi)*(Ai - Bi));
    } else if(i > 0) {
        return (Pi-Ai)*_S1D(i-1, j, mu, p, Ai, Bi, Pi) + (i-1)*_S1D(i-2, j, mu, p, Ai, Bi, Pi)/(2*p) + j*_S1D(i-1, j-1, mu, p, Ai, Bi, Pi)/(2*p);
    } else {
        return (Pi-Bi)*_S1D(i, j-1, mu, p, Ai, Bi, Pi) + i*_S1D(i-1, j-1, mu, p, Ai, Bi, Pi)/(2*p) + (j-1)*_S1D(i, j-2, mu, p, Ai, Bi, Pi)/(2*p);
    }
}

double _T1D(int i, int j, double a, double b, double mu, double p, double Ai, double Bi, double Pi) {
    
    if(i < 0 || j < 0) return 0.0;
    else if(i == 0 && j == 0) {
        return (a-2*a*a*((Pi-Ai)*(Pi-Ai) + 1/(2*p)))*_S1D(0, 0, mu, p, Ai, Bi, Pi);
    } else if(i > 0) {
        return (Pi-Ai)*_T1D(i-1, j, a, b, mu, p, Ai, Bi, Pi) + ((i-1)*_T1D(i-2, j, a, b, mu, p, Ai, Bi, Pi) + j*_T1D(i-1, j-1, a, b, mu, p, Ai, Bi, Pi))/(2*p) + b*(2*a*_S1D(i, j, mu, p, Ai, Bi, Pi) - (i-1)*_S1D(i-2, j, mu, p, Ai, Bi, Pi))/p;
    } else {
        return (Pi-Bi)*_T1D(i, j-1, a, b, mu, p, Ai, Bi, Pi) + (j*_T1D(i-1, j-1, a, b, mu, p, Ai, Bi, Pi) + (j-1)*_T1D(i, j-2, a, b, mu, p, Ai, Bi, Pi))/(2*p) + a*(2*b*_S1D(i, j, mu, p, Ai, Bi, Pi) - (j-1)*_S1D(i, j-1, mu, p, Ai, Bi, Pi))/p;
    }
}

double overlap_pgto(const PrimitiveGaussian& A, const PrimitiveGaussian& B) {
    ProductResult result = product(A, B);

    double p = result.p;
    double mu = result.mu;
    Vec3& P = result.P;
    
    int i = A.ang[0];
    int k = A.ang[1];
    int m = A.ang[2];

    int j = B.ang[0];
    int l = B.ang[1];
    int n = B.ang[2];

    double Ax = A.center[0];
    double Ay = A.center[1];
    double Az = A.center[2];

    double Bx = B.center[0];
    double By = B.center[1];
    double Bz = B.center[2];

    double Px = P[0];
    double Py = P[1];
    double Pz = P[2];

    double Sij = _S1D(i, j, mu, p, Ax, Bx, Px);
    double Skl = _S1D(k, l, mu, p, Ay, By, Py);
    double Smn = _S1D(m, n, mu, p, Az, Bz, Pz);

    return Sij * Skl * Smn * A.norm * B.norm;
}

double kinetic_pgto(PrimitiveGaussian& A, PrimitiveGaussian& B) {
    ProductResult result = product(A, B);
    double p = result.p;
    double mu = result.mu;
    Vec3& P = result.P;

    double a = A.alpha;
    double b = B.alpha;

    int i = A.ang[0];
    int k = A.ang[1];
    int m = A.ang[2];

    int j = B.ang[0];
    int l = B.ang[1];
    int n = B.ang[2];

    double Ax = A.center[0];
    double Ay = A.center[1];
    double Az = A.center[2];

    double Bx = B.center[0];
    double By = B.center[1];
    double Bz = B.center[2];

    double Px = P[0];
    double Py = P[1];
    double Pz = P[2];

    double Sij = _S1D(i, j, mu, p, Ax, Bx, Px);
    double Skl = _S1D(k, l, mu, p, Ay, By, Py);
    double Smn = _S1D(m, n, mu, p, Az, Bz, Pz);

    double Tij = _T1D(i, j, a, b, mu, p, Ax, Bx, Px);
    double Tkl = _T1D(k, l, a, b, mu, p, Ay, By, Py);
    double Tmn = _T1D(m, n, a, b, mu, p, Az, Bz, Pz);

    return (Tij*Skl*Smn + Sij*Tkl*Smn + Sij*Skl*Tmn)*A.norm*B.norm;
}

double nucatr_pgto(PrimitiveGaussian& A, PrimitiveGaussian& B, Vec3 C) {
    ProductResult result = product(A, B);
    double p = result.p;
    double mu = result.mu;
    double RAB2 = result.RAB2;
    Vec3 P = result.P;

    Vec3 PC = P-C;
    Vec3 PA = P-A.center;
    Vec3 PB = P-B.center;

    double XPC = PC[0]; double YPC = PC[1]; double ZPC = PC[2];
    double XPA = PA[0]; double YPA = PA[1]; double ZPA = PA[2];
    double XPB = PB[0]; double YPB = PB[1]; double ZPB = PB[2];

    double RPC2 = dot(PC, PC);
    double Kab = std::exp(-mu*RAB2);
    double base_pref = (2*M_PI/p)*Kab;

    int i = A.ang[0]; int k = A.ang[1]; int m = A.ang[2];
    int j = B.ang[0]; int l = B.ang[1]; int n = B.ang[2];

    std::map<NThetaKey, double> cache;
    
    auto theta = [&](auto&& self, int N, int i, int j, int k, int l, int m, int n) -> double {
        if(std::min({i, j, k, l, m, n}) < 0) return 0.0;

        NThetaKey key{N, i, j, k, l, m, n};

        auto found = cache.find(key);
        if(found != cache.end()) {
            return found->second;
        }

        double result;

        if(i == 0 && j == 0 && k == 0 && l == 0 && m == 0 && n == 0) result = base_pref*boys_function(N, p*RPC2);
        else if(i > 0) {
            i -= 1;
            result = XPA*self(self, N, i, j, k, l, m, n) + (i*self(self, N, i-1, j, k, l, m, n) + j*self(self, N, i, j-1, k, l, m, n))/(2*p) - XPC*self(self, N+1, i, j, k, l, m, n) - (i*self(self, N+1, i-1, j, k, l, m, n) + j*self(self, N+1, i, j-1, k, l, m, n))/(2*p);
        } else if(j > 0) {
            j -= 1;
            result = XPB*self(self, N, i, j, k, l, m, n) + (i*self(self, N, i-1, j, k, l, m, n) + j*self(self, N, i, j-1, k, l, m, n))/(2*p) - XPC*self(self, N+1, i, j, k, l, m, n) - (i*self(self, N+1, i-1, j, k, l, m, n) + j*self(self, N+1, i, j-1, k, l, m, n))/(2*p);
        } else if(k > 0) {
            k -= 1;
            result = YPA*self(self, N, i, j, k, l, m, n) + (k*self(self, N, i, j, k-1, l, m, n) + l*self(self, N, i, j, k, l-1, m, n))/(2*p) - YPC*self(self, N+1, i, j, k, l, m, n) - (k*self(self, N+1, i, j, k-1, l, m, n) + l*self(self, N+1, i, j, k, l-1, m, n))/(2*p);
        } else if(l > 0) {
            l -= 1;
            result = YPB*self(self, N, i, j, k, l, m, n) + (k*self(self, N, i, j, k-1, l, m, n) + l*self(self, N, i, j, k, l-1, m, n))/(2*p) - YPC*self(self, N+1, i, j, k, l, m, n) - (k*self(self, N+1, i, j, k-1, l, m, n) + l*self(self, N+1, i, j, k, l-1, m, n))/(2*p);
        } else if(m > 0) {
            m -= 1;
            result = ZPA*self(self, N, i, j, k, l, m, n) + (m*self(self, N, i, j, k, l, m-1, n) + n*self(self, N, i, j, k, l, m, n-1))/(2*p) - ZPC*self(self, N+1, i, j, k, l, m, n) - (m*self(self, N+1, i, j, k, l, m-1, n) + n*self(self, N+1, i, j, k, l, m, n-1))/(2*p);
        } else {
            n -= 1;
            result = ZPB*self(self, N, i, j, k, l, m, n) + (m*self(self, N, i, j, k, l, m-1, n) + n*self(self, N, i, j, k, l, m, n-1))/(2*p) - ZPC*self(self, N+1, i, j, k, l, m, n) - (m*self(self, N+1, i, j, k, l, m-1, n) + n*self(self, N+1, i, j, k, l, m, n-1))/(2*p);
        }
        cache.emplace(key, result);
        return result;
    };

    double value = theta(theta, 0, i, j, k, l, m, n);
    return value*A.norm*B.norm;
}

double twoel_chem_pgto(PrimitiveGaussian& A, PrimitiveGaussian& B, PrimitiveGaussian& C, PrimitiveGaussian& D) {
    ProductResult productAB = product(A, B);
    ProductResult productCD = product(C, D);
    double p = productAB.p; double mu = productAB.mu; double RAB2 = productAB.RAB2; Vec3 P = productAB.P;
    double q = productCD.p; double nu = productCD.mu; double RCD2 = productCD.RAB2; Vec3 Q = productCD.P;
    double alpha = (p * q) / (p + q);

    int ix = A.ang[0]; int iy = A.ang[1]; int iz = A.ang[2];
    int jx = B.ang[0]; int jy = B.ang[1]; int jz = B.ang[2];
    int kx = C.ang[0]; int ky = C.ang[1]; int kz = C.ang[2];
    int lx = D.ang[0]; int ly = D.ang[1]; int lz = D.ang[2];
    
    Vec3 PQ = P - Q;
    Vec3 PA = P - A.center;
    Vec3 PB = P - B.center;
    Vec3 QC = Q - C.center;
    Vec3 QD = Q - D.center;

    double XPA = PA[0]; double YPA = PA[1]; double ZPA = PA[2];
    double XPB = PB[0]; double YPB = PB[1]; double ZPB = PB[2];
    double XQC = QC[0]; double YQC = QC[1]; double ZQC = QC[2];
    double XQD = QD[0]; double YQD = QD[1]; double ZQD = QD[2];
    double XPQ = PQ[0]; double YPQ = PQ[1]; double ZPQ = PQ[2];

    double RPQ2 = dot(PQ, PQ);
    double Kab = std::exp(-mu * RAB2);
    double Kcd = std::exp(-nu * RCD2);
    double pre = (2 * std::pow(M_PI, 5.0 / 2.0)) / (p * q * std::sqrt(p + q));
    double base_pref = Kab * Kcd * pre;

    std::map<EThetaKey, double> cache;

    auto theta = [&](auto&& self, int N, int ix, int jx, int kx, int lx, int iy, int jy, int ky, int ly, int iz, int jz, int kz, int lz) -> double {
        if(std::min({ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz}) < 0) return 0.0;

        EThetaKey key{N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz};

        auto found = cache.find(key);
        if(found != cache.end()) {
            return found->second;
        }

        double result;

        if(ix == 0 && jx == 0 && kx == 0 && lx == 0 && iy == 0 && jy == 0 && ky == 0 && ly == 0 && iz == 0 && jz == 0 && kz == 0 && lz == 0) result = base_pref*boys_function(N, alpha*RPQ2);
        else if(ix > 0) {
            ix -= 1;
            result = XPA*self(self, N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*XPQ*self(self,N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/p 
                    + ix*(self(self, N, ix-1, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*self(self, N+1, ix-1, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/p)/(2*p) 
                    + jx*(self(self, N, ix, jx-1, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*self(self, N+1, ix, jx-1, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/p)/(2*p) 
                    + kx/(2*(p+q))*self(self, N+1, ix, jx, kx-1, lx, iy, jy, ky, ly, iz, jz, kz, lz) + lx/(2*(p+q))*self(self, N+1, ix, jx, kx, lx-1, iy, jy, ky, ly, iz, jz, kz, lz);
            
        } else if (jx > 0) {
            jx -= 1;
            result = XPB*self(self, N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*XPQ*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/p 
                    + ix*(self(self, N, ix-1, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*self(self ,N+1, ix-1, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/p)/(2*p) 
                    + jx*(self(self, N, ix, jx-1, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*self(self, N+1, ix, jx-1, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/p)/(2*p) 
                    + kx/(2*(p+q))*self(self ,N+1, ix, jx, kx-1, lx, iy, jy, ky, ly, iz, jz, kz, lz) + lx/(2*(p+q))*self(self, N+1, ix, jx, kx, lx-1, iy, jy, ky, ly, iz, jz, kz, lz);
            
        } else if(kx > 0) {
            kx -= 1;
            result = XQC*self(self, N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) + alpha*XPQ*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/q 
                    + kx*(self(self, N, ix, jx, kx-1, lx, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*self(self, N+1, ix, jx, kx-1, lx, iy, jy, ky, ly, iz, jz, kz, lz)/q)/(2*q) 
                    + lx*(self(self, N, ix, jx, kx, lx-1, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*self(self, N+1, ix, jx, kx, lx-1, iy, jy, ky, ly, iz, jz, kz, lz)/q)/(2*q) 
                    + ix/(2*(p+q))*self(self, N+1, ix-1, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) + jx/(2*(p+q))*self(self, N+1, ix, jx-1, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz);
            
        } else if(lx > 0) {
            lx -= 1;
            result = XQD*self(self, N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) + alpha*XPQ*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/q 
                    + kx*(self(self, N, ix, jx, kx-1, lx, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*self(self, N+1, ix, jx, kx-1, lx, iy, jy, ky, ly, iz, jz, kz, lz)/q)/(2*q) 
                    + lx*(self(self, N, ix, jx, kx, lx-1, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*self(self, N+1, ix, jx, kx, lx-1, iy, jy, ky, ly, iz, jz, kz, lz)/q)/(2*q) 
                    + ix/(2*(p+q))*self(self, N+1, ix-1, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) + jx/(2*(p+q))*self(self, N+1, ix, jx-1, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz);
            
        } 
        else if(iy > 0) {
            iy -= 1;
            result = YPA*self(self, N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*YPQ*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/p 
                    + iy*(self(self, N, ix, jx, kx, lx, iy-1, jy, ky, ly, iz, jz, kz, lz) - alpha*self(self, N+1, ix, jx, kx, lx, iy-1, jy, ky, ly, iz, jz, kz, lz)/p)/(2*p) 
                    + jy*(self(self, N, ix, jx, kx, lx, iy, jy-1, ky, ly, iz, jz, kz, lz) - alpha*self(self, N+1, ix, jx, kx, lx, iy, jy-1, ky, ly, iz, jz, kz, lz)/p)/(2*p) 
                    + ky/(2*(p+q))*self(self, N+1, ix, jx, kx, lx, iy, jy, ky-1, ly, iz, jz, kz, lz) + ly/(2*(p+q))*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly-1, iz, jz, kz, lz);
            
        } else if(jy > 0) {
            jy -= 1;
            result = YPB*self(self, N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*YPQ*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/p 
                    + iy*(self(self, N, ix, jx, kx, lx, iy-1, jy, ky, ly, iz, jz, kz, lz) - alpha*self(self, N+1, ix, jx, kx, lx, iy-1, jy, ky, ly, iz, jz, kz, lz)/p)/(2*p) 
                    + jy*(self(self, N, ix, jx, kx, lx, iy, jy-1, ky, ly, iz, jz, kz, lz) - alpha*self(self, N+1, ix, jx, kx, lx, iy, jy-1, ky, ly, iz, jz, kz, lz)/p)/(2*p) 
                    + ky/(2*(p+q))*self(self, N+1, ix, jx, kx, lx, iy, jy, ky-1, ly, iz, jz, kz, lz) + ly/(2*(p+q))*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly-1, iz, jz, kz, lz);
            
        } else if(ky > 0) {
            ky -= 1;
            result = YQC*self(self, N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) + alpha*YPQ*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/q 
                    + ky*(self(self, N, ix, jx, kx, lx, iy, jy, ky-1, ly, iz, jz, kz, lz) - alpha*self(self, N+1, ix, jx, kx, lx, iy, jy, ky-1, ly, iz, jz, kz, lz)/q)/(2*q) 
                    + ly*(self(self, N, ix, jx, kx, lx, iy, jy, ky, ly-1, iz, jz, kz, lz) - alpha*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly-1, iz, jz, kz, lz)/q)/(2*q) 
                    + iy/(2*(p+q))*self(self, N+1, ix, jx, kx, lx, iy-1, jy, ky, ly, iz, jz, kz, lz) + jy/(2*(p+q))*self(self, N+1, ix, jx, kx, lx, iy, jy-1, ky, ly, iz, jz, kz, lz);
            
        } else if(ly > 0) {
            ly -= 1;
            result = YQD*self(self, N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) + alpha*YPQ*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/q 
                    + ky*(self(self, N, ix, jx, kx, lx, iy, jy, ky-1, ly, iz, jz, kz, lz) - alpha*self(self, N+1, ix, jx, kx, lx, iy, jy, ky-1, ly, iz, jz, kz, lz)/q)/(2*q) 
                    + ly*(self(self, N, ix, jx, kx, lx, iy, jy, ky, ly-1, iz, jz, kz, lz) - alpha*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly-1, iz, jz, kz, lz)/q)/(2*q) 
                    + iy/(2*(p+q))*self(self, N+1, ix, jx, kx, lx, iy-1, jy, ky, ly, iz, jz, kz, lz) + jy/(2*(p+q))*self(self, N+1, ix, jx, kx, lx, iy, jy-1, ky, ly, iz, jz, kz, lz);
            
        }
        else if(iz > 0) {
            iz -= 1;
            result = ZPA*self(self, N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*ZPQ*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/p 
                    + iz*(self(self, N, ix, jx, kx, lx, iy, jy, ky, ly, iz-1, jz, kz, lz) - alpha*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz-1, jz, kz, lz)/p)/(2*p) 
                    + jz*(self(self, N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz-1, kz, lz) - alpha*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz-1, kz, lz)/p)/(2*p) 
                    + kz/(2*(p+q))*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz-1, lz) + lz/(2*(p+q))*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz-1);
            
        } else if(jz > 0) {
            jz -= 1;
            result = ZPB*self(self, N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*ZPQ*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/p 
                    + iz*(self(self, N, ix, jx, kx, lx, iy, jy, ky, ly, iz-1, jz, kz, lz) - alpha*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz-1, jz, kz, lz)/p)/(2*p) 
                    + jz*(self(self, N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz-1, kz, lz) - alpha*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz-1, kz, lz)/p)/(2*p) 
                    + kz/(2*(p+q))*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz-1, lz) + lz/(2*(p+q))*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz-1);
            
        } else if(kz > 0) {
            kz -= 1;
            result = ZQC*self(self, N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) + alpha*ZPQ*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/q 
                    + kz*(self(self, N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz-1, lz) - alpha*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz-1, lz)/q)/(2*q) 
                    + lz*(self(self, N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz-1) - alpha*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz-1)/q)/(2*q) 
                    + iz/(2*(p+q))*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz-1, jz, kz, lz) + jz/(2*(p+q))*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz-1, kz, lz);
            
        } else {
            lz -= 1;
            result = ZQD*self(self, N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) + alpha*ZPQ*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/q 
                    + kz*(self(self, N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz-1, lz) - alpha*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz-1, lz)/q)/(2*q) 
                    + lz*(self(self, N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz-1) - alpha*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz-1)/q)/(2*q) 
                    + iz/(2*(p+q))*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz-1, jz, kz, lz) + jz/(2*(p+q))*self(self, N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz-1, kz, lz);
            
        }
        cache.emplace(key, result);
        return result;
    };

    double value = theta(theta, 0, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz);
    return value * A.norm * B.norm * C.norm * D.norm;
}

double twoel_phys_pgto(PrimitiveGaussian& A, PrimitiveGaussian& B, PrimitiveGaussian& C, PrimitiveGaussian& D) {

    return twoel_chem_pgto(A, C, B, D);
}

double overlap_cgto(ContractedGaussian& A, ContractedGaussian& B) {

    double S = 0.0;

    for(PrimitiveGaussian& Ap : A.primitives) {
        for(PrimitiveGaussian& Bp : B.primitives) {
            S += Ap.coeff*Bp.coeff*overlap_pgto(Ap, Bp);
        }
    }
    return S*A.norm*B.norm;
}

double kinetic_cgto(ContractedGaussian& A, ContractedGaussian& B) {

    double T = 0.0;

    for(PrimitiveGaussian& Ap : A.primitives) {
        for(PrimitiveGaussian&Bp : B.primitives) {
            T += Ap.coeff*Bp.coeff*kinetic_pgto(Ap, Bp);
        }
    }
    return T*A.norm*B.norm;
}

double nucatr_cgto(ContractedGaussian& A, ContractedGaussian& B, Vec3 C) {

    double N = 0.0;

    for(PrimitiveGaussian& Ap : A.primitives) {
        for(PrimitiveGaussian& Bp : B.primitives) {
            N += Ap.coeff*Bp.coeff*nucatr_pgto(Ap, Bp, C);
        }
    }
    return N*A.norm*B.norm;
}
double twoel_chem_cgto(ContractedGaussian& A, ContractedGaussian& B, ContractedGaussian& C, ContractedGaussian& D) {

    double E = 0.0;

    for(PrimitiveGaussian& Ap : A.primitives) {
        for(PrimitiveGaussian& Bp : B.primitives) {
            for(PrimitiveGaussian& Cp : C.primitives) {
                for(PrimitiveGaussian& Dp : D.primitives) {
                    E += Ap.coeff*Bp.coeff*Cp.coeff*Dp.coeff*twoel_chem_pgto(Ap, Bp, Cp, Dp);
                }
            }
        }
    }
    return E*A.norm*B.norm*C.norm*D.norm;
}

double twoel_phys_cgto(ContractedGaussian& A, ContractedGaussian& B, ContractedGaussian& C, ContractedGaussian& D) {

    return twoel_chem_cgto(A, C, B, D);
}