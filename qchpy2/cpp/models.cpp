#include "integrals.hpp"

int Molecule::num_electrons() {
    int total_electrons = 0;
    for (const auto& atom : atoms) {
        total_electrons += atom.atomic_number;
    }
    return total_electrons - charge;
}

void BasisSet::add_cgto(const ContractedGaussian& cgto) {
    cgtos.emplace_back(cgto);
}