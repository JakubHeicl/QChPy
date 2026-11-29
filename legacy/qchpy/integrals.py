import numpy as np
from tqdm import tqdm
from dataclasses import dataclass
from numba import njit

from .gaussian_calc import ContractedGaussian, twoel_cgto, kinetic_cgto, nucatr_cgto, overlap_cgto
from .utils import Atom

def convert_h(h_ao: np.ndarray, C: np.ndarray) -> np.ndarray:
    """
    Converts one-electron integrals from AO to MO basis using the formula h_mol[p,q] = sum_{a,b} C[a,p]^* h_ao[a,b] C[b,q]
    """

    return np.einsum("ap,ab,bq->pq", C.conj(), h_ao, C, optimize=True)

def convert_g(g_ao: np.ndarray, C: np.ndarray) -> np.ndarray:
    """
    Converts two-electron integrals from AO to MO basis using the formula g_mol[p,q,r,s] = sum_{a,b,c,d} C[a,p]^* C[b,q]^* g_ao[a,b,c,d] C[c,r] C[d,s]
    """

    return np.einsum("ap,bq,abcd,cr,ds->pqrs", C.conj(), C.conj(), g_ao, C, C, optimize=True)

@dataclass
class AOIntegrals:
    eri: np.ndarray
    H: np.ndarray
    S: np.ndarray
    enuc: float

def build_ao_integrals(cgtos: list[ContractedGaussian], atoms: list[Atom], eri_thresh: float = 1e-10) -> AOIntegrals:
    eri = build_eri(cgtos, eri_thresh)
    H = build_h(cgtos, atoms)
    S = build_S(cgtos)
    enuc = build_Enuc(atoms)

    return AOIntegrals(eri=eri, H=H, S=S, enuc=enuc)

def build_eri(cgtos: list[ContractedGaussian], eri_thresh: float = 1e-10) -> np.ndarray:
    n = len(cgtos)
    eri = np.zeros((n, n, n, n), dtype=np.float64)

    def pair_index(a, b):
        return a*(a+1)//2 + b
    
    npair = n * (n + 1) // 2
    bounds = np.zeros(npair)

    for i in tqdm(range(n), desc="Schwarz screening prep", smoothing=0.1):
        for j in range(i + 1):
            pij = pair_index(i, j)
            bounds[pij] = np.sqrt(abs(twoel_cgto(cgtos[i], cgtos[j], cgtos[i], cgtos[j])))

    bar = tqdm(total=npair*npair, desc="Building ERI", smoothing=0.1)
    for i in range(n):
        for j in range(i+1):
            pij = pair_index(i, j)
            for k in range(n):
                for l in range(k+1):
                    pkl = pair_index(k, l)
                    if pij < pkl:
                        bar.update(1)
                        continue
                    if bounds[pij] * bounds[pkl] < eri_thresh:
                        bar.update(1)
                        continue
                        
                    v = twoel_cgto(cgtos[i], cgtos[j], cgtos[k], cgtos[l])
                    bar.update(1)

                    eri[i,j,k,l] = v
                    eri[j,i,k,l] = v
                    eri[i,j,l,k] = v
                    eri[j,i,l,k] = v
                    eri[k,l,i,j] = v
                    eri[l,k,i,j] = v
                    eri[k,l,j,i] = v
                    eri[l,k,j,i] = v
                    
    np.save("eri.npy", eri)
    return eri

def build_h(cgtos: list[ContractedGaussian], atoms: list[Atom]) -> np.ndarray:

    H = np.zeros((len(cgtos), len(cgtos)))

    for i, A in enumerate(cgtos):
        for j, B in enumerate(cgtos):

            H[i][j] = kinetic_cgto(A, B)

            for atom in atoms:
                Z = atom.Z
                coor = atom.coor

                H[i][j] += -Z*nucatr_cgto(A, B, coor)
    
    return H

def build_S(cgtos: list[ContractedGaussian]):

    S = np.zeros((len(cgtos), len(cgtos)))

    for i, A in enumerate(cgtos):
        for j, B in enumerate(cgtos):
            S[i][j] = overlap_cgto(A, B)

    return S

def build_Enuc(atoms: list[Atom]) -> float:
    Enuc = 0.0
    for a in range(len(atoms)):
        Za = atoms[a].Z
        Ra = atoms[a].coor
        for b in range(a + 1, len(atoms)):
            Zb = atoms[b].Z
            Rb = atoms[b].coor
            Rab = np.linalg.norm(Ra - Rb)
            if Rab < 1e-12:
                raise ValueError("Two nuclei are at the same position (R_AB ~ 0).")
            Enuc += Za * Zb / Rab

    return Enuc