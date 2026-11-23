import numpy as np
from scipy.linalg import eigh

from .gaussian_calc import *
from .basis_set import *

def pack_ghf_matrix(A: np.ndarray) -> np.ndarray:
    nao = A.shape[0]
    return A.transpose(0, 2, 1, 3).reshape(2 * nao, 2 * nao)

def unpack_ghf_matrix(A_flat: np.ndarray, nao: int) -> np.ndarray:
    return A_flat.reshape(nao, 2, nao, 2).transpose(0, 2, 1, 3)

def unpack_ghf_coeff(C_flat: np.ndarray, nao: int) -> np.ndarray:
    return C_flat.reshape(nao, 2, -1)

def build_F_ghf(P: np.ndarray, eri: np.ndarray, H: np.ndarray) -> np.ndarray:
    delta = np.identity(2)

    Hb = np.einsum("cm,as->cmas", H, delta, optimize=True)

    J = np.einsum("nloo,cmnl->cm", P, eri, optimize=True)
    Jb = np.einsum("as,cm->cmas", delta, J, optimize=True)

    Kb = np.einsum("lnsa,cnlm->cmas", P, eri, optimize=True)

    F = Hb + Jb - Kb

    F_flat = pack_ghf_matrix(F)
    F_flat = 0.5 * (F_flat + F_flat.conj().T)
    return unpack_ghf_matrix(F_flat, H.shape[0])

def build_S_ghf(S: np.ndarray) -> np.ndarray:
    delta = np.eye(2)
    return np.einsum("mn,as->mnas", S, delta, optimize=True)

def build_P_ghf(C: np.ndarray, n_elec: int) -> np.ndarray:  
    C_occ = C[:, :, :n_elec]
    P = np.einsum("msp,ntp->mnst", C_occ, C_occ.conj(), optimize=True)
    return P

def energy_ghf(H: np.ndarray, F: np.ndarray, P: np.ndarray) -> float:
    delta = np.eye(2, dtype=np.result_type(P.dtype, F.dtype, H.dtype))
    Hb = np.einsum("mn,st->mnst", H, delta, optimize=True)
    E = 0.5 * np.einsum("mnst,mnst->", P, Hb + F, optimize=True)
    return float(np.real(E))

def solve_ghf(F: np.ndarray, S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    F_flat = pack_ghf_matrix(F)
    S_flat = pack_ghf_matrix(S)
    eps, C_flat = eigh(F_flat, S_flat)
    C = unpack_ghf_coeff(C_flat, F.shape[0])
    return eps, C

def solve_rhf(F: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Fp = X.T @ F @ X
    eps, Cp = np.linalg.eigh(Fp)
    C = X @ Cp
    return eps, C

def build_X_rhf(S: np.ndarray, thresh: float = 1e-12) -> np.ndarray:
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

def scf_rhf(H: np.ndarray, 
            S: np.ndarray, 
            eri: np.ndarray, 
            enuc: float, 
            n_elec: int, 
            maxiter: int = 50, 
            damping: float = 0.1, 
            e_tol: float = 1e-8, 
            p_rms_tol: float = 1e-6) -> tuple[bool, int, float, float, np.ndarray, np.ndarray]:
    
    """
    Performs the SCF procedure for a closed-shell system.
    Args:
        eri: Electron repulsion integrals in the basis of contracted Gaussian functions (n_functions, n_functions, n_functions, n_functions)
        H: One-electron Hamiltonian matrix in the basis of contracted Gaussian functions (n_functions, n_functions)
        S: Overlap matrix in the basis of contracted Gaussian functions (n_functions, n_functions)
        enuc: Nuclear repulsion energy
        n_elec: Total number of electrons (must be even)
        maxiter: Maximum number of SCF iterations
        damping: Damping factor for density matrix mixing (0.0 means no damping)
        e_tol: Energy convergence tolerance (SCF converged if |dE| < e_tol)
        p_rms_tol: Density matrix convergence tolerance (SCF converged if p_rms < p_rms_tol)
    Returns:
        converged: True if SCF converged, False otherwise
        n_iterations: Number of iterations performed
        E_tot: Final total energy (electronic + nuclear)
        eps: Molecular orbital energies
        C: Molecular orbital coefficients
    """

    X = build_X_rhf(S)
    eps, C = solve_rhf(H, X)
    P = build_P_rhf(C, n_elec)
    E_elec = energy_rhf(H, H, P)
    E_tot = E_elec + enuc

    converged = False

    for iteration in range(maxiter):

        F = build_F_rhf(P, eri, H)

        eps, C = solve_rhf(F, X)

        P_new = build_P_rhf(C, n_elec)

        if damping > 0.0:
            P_new = (1.0 - damping) * P_new + damping * P

        E_elec_new = energy_rhf(H, F, P_new)
        E_tot_new = E_elec_new + enuc

        dP = P_new - P
        p_rms = np.sqrt(np.mean(dP * dP))

        dE = E_tot_new - E_tot

        P = P_new
        E_tot = E_tot_new

        if abs(dE) < e_tol and p_rms < p_rms_tol:
            converged = True
            break

    F_final = build_F_rhf(P, eri, H)
    eps, C = solve_rhf(F_final, X)
    E_elec_final = energy_rhf(H, F_final, P)
    E_tot_final = E_elec_final + enuc

    return converged, iteration + 1, E_tot_final, E_elec_final, eps, C


def scf_ghf(H: np.ndarray, 
            S: np.ndarray, 
            eri: np.ndarray, 
            enuc: float, 
            n_elec: int, 
            maxiter: int = 50, 
            damping: float = 0.1, 
            e_tol: float = 1e-8, 
            p_rms_tol: float = 1e-6) -> tuple[bool, int, float, float, np.ndarray, np.ndarray]:
    
    Sb = build_S_ghf(S)
    Hb = np.einsum("mn,st->mnst", H, np.eye(2), optimize=True)
    eps, C = solve_ghf(Hb, Sb)
    P = build_P_ghf(C, n_elec)
    E_elec = energy_ghf(H, Hb, P)
    E_tot = E_elec + enuc

    converged = False

    for iteration in range(maxiter):

        F = build_F_ghf(P, eri, H)

        eps, C = solve_ghf(F, Sb)

        P_new = build_P_ghf(C, n_elec)

        if damping > 0.0:
            P_new = (1.0 - damping) * P_new + damping * P

        E_elec_new = energy_ghf(H, F, P_new)
        E_tot_new = E_elec_new + enuc

        dP = P_new - P
        p_rms = np.sqrt(np.mean(dP * dP))

        dE = E_tot_new - E_tot

        P = P_new
        E_tot = E_tot_new

        if abs(dE) < e_tol and p_rms < p_rms_tol:
            converged = True
            break

    F_final = build_F_ghf(P, eri, H)
    eps, C = solve_ghf(F_final, Sb)
    E_elec_final = energy_ghf(H, F_final, P)
    E_tot_final = E_elec_final + enuc

    return converged, iteration + 1, E_tot_final, E_elec_final, eps, C