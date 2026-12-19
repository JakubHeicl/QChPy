#include "integrals.hpp"

int pair_index(int a, int b) {
    return a*(a+1)/2 + b;
}

void report_progress(
    const std::string& description,
    int completed,
    int total,
    const ProgressCallback& callback
) {
    if (callback) {
        callback(description, completed, total);
    }
}

Tensor calculate_eri(vector<ContractedGaussian>& cgtos, double eri_thresh, const ProgressCallback& callback) {

    int n = cgtos.size();
    Tensor eri = Tensor(n, vector<vector<vector<double>>>(n, vector<vector<double>>(n, vector<double>(n, 0.0))));
    
    int report_every = 1000;

    int npair = n*(n+1)/2;

    vector<array<int, 2>> pairs = vector<array<int, 2>>(npair, {0, 0});

    int total = npair * (npair + 1)/2;
    vector<double> bounds = vector<double>(npair, 0.0);
    
    for(int i = 0; i < n; ++i) {
        for(int j = 0; j < i + 1; ++j) {
            int pij = pair_index(i, j);
            pairs[pij] = {i, j};
            bounds[pij] = std::sqrt(std::abs(twoel_chem_cgto(cgtos[i], cgtos[j], cgtos[i], cgtos[j])));
            report_progress("schwarz", pij + 1, npair, callback);
        }
    }
    report_progress("schwarz", npair, npair, callback);
    
    int completed = 0;

    for(int pij = 0; pij < npair; ++pij) {
        int i = pairs[pij][0]; int j = pairs[pij][1];
        for(int pkl = 0; pkl < pij + 1; ++pkl) {
            int k = pairs[pkl][0]; int l = pairs[pkl][1];
            completed += 1;

            if(bounds[pij] * bounds[pkl] >= eri_thresh) {
                double value = twoel_phys_cgto(cgtos[i], cgtos[k], cgtos[j], cgtos[l]);

                eri[i][k][j][l] = value;
                eri[j][k][i][l] = value;
                eri[i][l][j][k] = value;
                eri[j][l][i][k] = value;
                eri[k][i][l][j] = value;
                eri[l][i][k][j] = value;
                eri[k][j][l][i] = value;
                eri[l][j][k][i] = value;
            }

            if (callback && (completed % report_every == 0 || completed == total)) {
                callback("eri", completed, total);
            }
        }
    }
    report_progress("eri", total, total, callback);

    return eri;
}

Matrix calculate_h(vector<ContractedGaussian>& cgtos, vector<Atom>& atoms, const ProgressCallback& callback) {

    int n = cgtos.size(); 
    Matrix H = Matrix(n, vector<double>(n, 0.0));

    for(int i = 0; i < n; ++i) {
        for(int j = 0; j < n; ++j) {
            H[i][j] = kinetic_cgto(cgtos[i], cgtos[j]);

            for(Atom& atom : atoms) {
                int Z = atom.atomic_number;
                Vec3 pos = atom.position;

                H[i][j] += -Z*nucatr_cgto(cgtos[i], cgtos[j], pos);
            }
            report_progress("core", i*n + j + 1, n*n, callback);
        }
    }
    report_progress("core", n*n, n*n, callback);

    return H;
}

Matrix calculate_S(vector<ContractedGaussian>& cgtos, const ProgressCallback& callback) {

    int n = cgtos.size();
    Matrix S = Matrix(n, vector<double>(n, 0.0));

    for(int i = 0; i < n; ++i) {
        for(int j = 0; j < n; ++j) {
            S[i][j] = overlap_cgto(cgtos[i], cgtos[j]);
            report_progress("overlap", i*n + j + 1, n*n, callback);
        }
    }
    report_progress("overlap", n*n, n*n, callback);

    return S;
}

double calculate_nuc_E(const vector<Atom>& atoms) {
    double Enuc = 0.0;

    for (std::size_t a = 0; a < atoms.size(); ++a) {
        for (std::size_t b = a + 1; b < atoms.size(); ++b) {
            Vec3 R = atoms[a].position - atoms[b].position;
            double Rab = std::sqrt(dot(R, R));

            if (Rab < 1e-12) {
                throw std::runtime_error(
                    "Two nuclei are at the same position (R_AB ~ 0)."
                );
            }

            Enuc += atoms[a].atomic_number * atoms[b].atomic_number / Rab;
        }
    }

    return Enuc;
}

AOIntegrals calculate_ao_integrals(BasisSet& basis_set, Molecule& molecule, double eri_thresh, const ProgressCallback& callback) {

    vector<ContractedGaussian>& cgtos = basis_set.cgtos;
    vector<Atom>& atoms = molecule.atoms;

    Matrix S = calculate_S(cgtos, callback);
    Matrix H = calculate_h(cgtos, atoms, callback);
    Tensor eri = calculate_eri(cgtos, eri_thresh, callback);
    double Enuc = calculate_nuc_E(atoms);

    AOIntegrals result{S, H, eri, Enuc};

    return result;
}