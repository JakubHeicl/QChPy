
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <array>
#include <cmath>

namespace py = pybind11;

double overlap(
    double alpha,
    double beta,
    const std::array<double, 3>& A,
    const std::array<double, 3>& B
) {
    double p = alpha + beta;
    double mu = alpha * beta / p;

    double R2 = 0.0;

    for (int i = 0; i < 3; ++i) {
        double d = A[i] - B[i];
        R2 += d * d;
    }

    double prefactor = std::pow(M_PI / p, 1.5);

    return prefactor * std::exp(-mu * R2);
}

// Zpřístupnění funkce Pythonu
PYBIND11_MODULE(qc_integrals, m) {
    m.doc() = "Quantum chemistry integrals in C++";

    m.def("overlap", &overlap,
          "Primitive unnormalized s-s overlap integral");
}
