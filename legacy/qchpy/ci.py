from pathlib import Path
from dataclasses import dataclass
import numpy as np

from .ci_builder import build_ci_hamiltonian_bruteforce, dets_fci, dets_cisd 
from .integrals import AOIntegrals, build_ao_integrals, convert_h, convert_g
from .hf import GHFResult

@dataclass  
class CIResult:
    eps: np.ndarray
    Es: np.ndarray
    C: np.ndarray
    dets: list[int]

def fci(h_mol: np.ndarray, g_mol: np.ndarray, n_elec: int, enuc: float) -> CIResult:

    n_orb = h_mol.shape[0]

    dets = dets_fci(n_orb, n_elec)
    H_fci = build_ci_hamiltonian_bruteforce(h_mol, g_mol, dets, n_orb, n_elec)

    eps, C = np.linalg.eigh(H_fci)
    Es = eps + enuc
    return CIResult(eps, Es, C, dets)

def cisd(h_mol: np.ndarray, g_mol: np.ndarray, n_elec: int, enuc: float) -> CIResult:

    n_orb = h_mol.shape[0]

    dets = dets_cisd(n_orb, n_elec)
    H_cisd = build_ci_hamiltonian_bruteforce(h_mol, g_mol, dets, n_orb, n_elec)

    eps, C = np.linalg.eigh(H_cisd)
    Es = eps + enuc
    return CIResult(eps, Es, C, dets)

def prepare_ci(ghf_result: GHFResult, ao_integrals: AOIntegrals) -> tuple[np.ndarray, np.ndarray]:

    h_ao = ao_integrals.H
    g_ao = ao_integrals.eri.transpose(0, 2, 1, 3) 

    n = h_ao.shape[0]

    h_n = np.zeros((2*n, 2*n), dtype=h_ao.dtype)
    h_n[:n, :n] = h_ao
    h_n[n:, n:] = h_ao

    g_n = np.zeros((2*n, 2*n, 2*n, 2*n), dtype=g_ao.dtype)
    g_n[:n, :n, :n, :n] = g_ao
    g_n[:n, n:, :n, n:] = g_ao
    g_n[n:, :n, n:, :n] = g_ao
    g_n[n:, n:, n:, n:] = g_ao

    C_n = np.zeros((ghf_result.C.shape[0] * 2, ghf_result.C.shape[2]), dtype=ghf_result.C.dtype)
    C_n[:ghf_result.C.shape[0], :] = ghf_result.C[:, 0, :]
    C_n[ghf_result.C.shape[0]:, :] = ghf_result.C[:, 1, :]
    
    h_mol = convert_h(h_n, C_n)
    g_mol = convert_g(g_n, C_n)

    return h_mol, g_mol
