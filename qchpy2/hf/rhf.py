import numpy as np

from .scf import run_scf
from ..models import AOIntegrals, Molecule, SCFOptions, SCFResult

def solve_rhf(F: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Fp = X.T @ F @ X
    eps, Cp = np.linalg.eigh(Fp)
    C = X @ Cp
    return eps, C

def build_orthogonalizer(S: np.ndarray, thresh: float = 1e-12) -> np.ndarray:
    s, U = np.linalg.eigh(S)
    if np.any(s < -1e-10):
        raise ValueError("Overlap matrix S has significantly negative eigenvalues (basis issue).")
    s_clipped = np.clip(s, thresh, None)
    X = (U * (s_clipped ** -0.5)) @ U.T

    return X

def build_P_rhf(C: np.ndarray, n_elec: int) -> np.ndarray:
    nocc = n_elec // 2
    Cocc = C[:, :nocc]
    P = 2.0 * (Cocc @ Cocc.T)
    return P

def build_F_rhf(P: np.ndarray, eri: np.ndarray, H: np.ndarray) -> np.ndarray:
    J = np.einsum("ls,mnls->mn", P, eri, optimize=True)

    K = np.einsum("ls,mlns->mn", P, eri, optimize=True)

    F = H + J - 0.5 * K
    F = 0.5 * (F + F.T)
    return F

def energy_rhf(H: np.ndarray, F: np.ndarray, P: np.ndarray) -> float:
    return 0.5 * np.einsum("mn,mn->", P, (H + F), optimize=True)

def scf_rhf(
    H: np.ndarray,
    S: np.ndarray,
    eri: np.ndarray,
    num_electrons: int,
    enuc: float,
    options: SCFOptions = SCFOptions()
) -> SCFResult:
    
    X = build_orthogonalizer(S)
    
    def build_fock(density: np.ndarray) -> np.ndarray:
        return build_F_rhf(density, eri, H)
    
    def density_from_fock(fock: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        eps, C = solve_rhf(fock, X)
        P = build_P_rhf(C, num_electrons)
        return eps, C, P
    
    def electronic_energy(density: np.ndarray, fock: np.ndarray) -> float:
        return energy_rhf(H, fock, density)
    
    _, C = solve_rhf(H, X)
    initial_density = build_P_rhf(C, num_electrons)
    
    return run_scf(
        initial_density=initial_density,
        build_fock=build_fock,
        density_from_fock=density_from_fock,
        electronic_energy=electronic_energy,
        enuc=enuc,
        options=options
    )
    
def rhf(ao_integrals: AOIntegrals, molecule: Molecule, options: SCFOptions = SCFOptions()) -> SCFResult:
    return scf_rhf(
        H=ao_integrals.core,
        S=ao_integrals.overlap,
        eri=ao_integrals.eri,
        num_electrons=molecule.num_electrons,
        enuc=ao_integrals.nuclear_repulsion,
        options=options
    )