import numpy as np
from scipy.linalg import eigh

from ..models import SCFOptions, SCFResult, AOIntegrals, Molecule
from .scf import run_scf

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

def build_P_ghf(C: np.ndarray, num_electrons: int) -> np.ndarray:  
    C_occ = C[:, :, :num_electrons]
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

def scf_ghf(
    H: np.ndarray,
    S: np.ndarray,
    eri: np.ndarray,
    num_electrons: int,
    enuc: float,
    options: SCFOptions = SCFOptions()
) -> SCFResult:
    
    spin_overlap = build_S_ghf(S)
    spin_hamiltonian = np.einsum("mn,st->mnst", H, np.eye(2), optimize=True)
    
    def build_fock(density: np.ndarray) -> np.ndarray:
        return build_F_ghf(density, eri, H)
    
    def density_from_fock(fock: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        eps, C = solve_ghf(fock, spin_overlap)
        P = build_P_ghf(C, num_electrons)
        return eps, C, P
    
    def electronic_energy(density: np.ndarray, fock: np.ndarray) -> float:
        return energy_ghf(H, fock, density)

    _, C = solve_ghf(spin_hamiltonian, spin_overlap)
    initial_density = build_P_ghf(C, num_electrons)
    
    return run_scf(
        initial_density=initial_density,
        build_fock=build_fock,
        density_from_fock=density_from_fock,
        electronic_energy=electronic_energy,
        enuc=enuc,
        options=options
    )
    
def ghf(ao_integrals: AOIntegrals, molecule: Molecule, options: SCFOptions = SCFOptions()) -> SCFResult:
    return scf_ghf(
        H=ao_integrals.core,
        S=ao_integrals.overlap,
        eri=ao_integrals.eri,
        num_electrons=molecule.num_electrons,
        enuc=ao_integrals.nuclear_repulsion,
        options=options
    )