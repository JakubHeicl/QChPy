import numpy as np

def transform_core(h_ao: np.ndarray, C: np.ndarray) -> np.ndarray:
    """
    Converts one-electron integrals from AO to MO basis using the formula h_mol[p,q] = sum_{a,b} C[a,p]^* h_ao[a,b] C[b,q]
    """

    return np.einsum("ap,ab,bq->pq", C.conj(), h_ao, C, optimize=True)

def transform_eri(eri_ao: np.ndarray, C: np.ndarray) -> np.ndarray:
    """
    Converts two-electron integrals from AO to MO basis using the formula g_mol[p,q,r,s] = sum_{a,b,c,d} C[a,p]^* C[b,q]^* g_ao[a,b,c,d] C[c,r] C[d,s]
    """

    return np.einsum("ap,bq,abcd,cr,ds->pqrs", C.conj(), C.conj(), eri_ao, C, C, optimize=True)

def transform_eri_ghf(eri_ao: np.ndarray, C: np.ndarray) -> np.ndarray:
    
    return np.einsum("msp,ntq,mnkl,ksr,ltw->pqrw", C.conj(), C.conj(), eri_ao, C, C, optimize=True)
    
def antisymmetrize_eri(eri: np.ndarray) -> np.ndarray:
    """
    Antisymmetrizes the two-electron integrals.
    """
    
    return eri - eri.transpose(0, 1, 3, 2)