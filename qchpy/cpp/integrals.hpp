#pragma once

#include <array>
#include <vector>
#include <stdexcept>
#include <cmath>
#include <functional>
#include <string>

using Vec3 = std::array<double, 3>;
using Ang = std::array<int, 3>;
using std::vector;
using std::array;
using ProgressCallback = std::function<void(const std::string&, int, int)>;

Vec3 operator-(const Vec3& A, const Vec3& B);
Vec3 operator+(const Vec3& A, const Vec3& B);
Vec3 operator*(const double a, const Vec3& A);
Vec3 operator/(const Vec3& A, const double a);

struct PrimitiveGaussian {
    double alpha;
    Vec3 center;
    Ang ang;
    double coeff;
    double norm;

    PrimitiveGaussian(double alpha, const Vec3& center, const Ang& ang, double coeff);
};

struct ContractedGaussian {
    Vec3 center;
    Ang ang;
    vector<PrimitiveGaussian> primitives;
    double norm;

    void add_primitive(double alpha, double coeff);
    double compute_norm() const;
};

struct ProductResult{
    double p;
    double mu;
    double RAB2;
    Vec3 P;
};

double boys_function(int n, double x, double eps = 1e-12);
int double_factorial(int n);
double primitive_norm(double alpha, int i, int j, int k);
double dot(const Vec3& A, const Vec3& B);
ProductResult product(const PrimitiveGaussian& A, const PrimitiveGaussian& B);
double _S1D(int i, int j, double mu, double p, double Ai, double Bi, double Pi);
double _T1D(int i, int j, double a, double b, double mu, double p, double Ai, double Bi, double Pi);
double overlap_pgto(const PrimitiveGaussian& A, const PrimitiveGaussian& B);
double kinetic_pgto(PrimitiveGaussian& A, PrimitiveGaussian& B);
double nucatr_pgto(PrimitiveGaussian& A, PrimitiveGaussian& B, Vec3 C);
double twoel_chem_pgto(PrimitiveGaussian& A, PrimitiveGaussian& B, PrimitiveGaussian& C, PrimitiveGaussian& D);
double twoel_phys_pgto(PrimitiveGaussian& A, PrimitiveGaussian& B, PrimitiveGaussian& C, PrimitiveGaussian& D);
double overlap_cgto(ContractedGaussian& A, ContractedGaussian& B);
double kinetic_cgto(ContractedGaussian& A, ContractedGaussian& B);
double nucatr_cgto(ContractedGaussian& A, ContractedGaussian& B, Vec3 C);
double twoel_chem_cgto(ContractedGaussian& A, ContractedGaussian& B, ContractedGaussian& C, ContractedGaussian& D);
double twoel_phys_cgto(ContractedGaussian& A, ContractedGaussian& B, ContractedGaussian& C, ContractedGaussian& D);

struct Atom {
    int atomic_number;
    Vec3 position;
};

struct Molecule {
    vector<Atom> atoms;
    int charge = 0;
    int multiplicity = 1;
    
    int num_electrons();
};

struct BasisSet {
    vector<ContractedGaussian> cgtos = vector<ContractedGaussian>();
    
    void add_cgto(const ContractedGaussian& cgto);
};

using Matrix = vector<vector<double>>;
using Tensor = vector<vector<vector<vector<double>>>>;

struct AOIntegrals {
    Matrix overlap;
    Matrix core;
    Tensor eri;
    double nuclear_repulsion;
};

Tensor calculate_eri(vector<ContractedGaussian>& cgtos, double eri_thresh = 1e-10, const ProgressCallback& callback = {});
Matrix calculate_h(vector<ContractedGaussian>& cgtos, vector<Atom>& atoms, const ProgressCallback& callback = {});
Matrix calculate_S(vector<ContractedGaussian>& cgtos, const ProgressCallback& callback = {});
double calculate_nuc_E(const vector<Atom>& atoms);
AOIntegrals calculate_ao_integrals(BasisSet& basis_set, Molecule& molecule, double eri_thresh = 1e-10, const ProgressCallback& callback = {});