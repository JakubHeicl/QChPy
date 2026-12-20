import numpy as np
from collections.abc import Callable

from .gaussian import (
    ContractedGaussian,
    twoel_chem_cgto,
    twoel_phys_cgto,
    kinetic_cgto,
    nucatr_cgto,
    overlap_cgto
)
from .models import Atom, BasisSet, Molecule, AOIntegrals
    
def pair_index(a, b):
    return a*(a+1)//2 + b

def report_progress(desc: str, completed: int, total: int, progress_callback: Callable[[str, int, int], None] | None) -> None:
    if progress_callback is not None:
        progress_callback(desc, completed, total)

def calculate_ao_integrals(
    basis_set: BasisSet, 
    molecule: Molecule, 
    eri_thresh: float = 1e-10, 
    progress_callback: Callable[[str, int, int], None] | None = None,
    backend: str = "cpp"
) -> AOIntegrals:
    
    if backend == "cpp":
        try:
            from .cpp import _integrals_cpp
            backend = "cpp"
        except ImportError:
            backend = "python"
            print("C++ backend not available. Falling back to Python implementation.")
             
    if backend == "cpp":
        overlap, core, eri, nuclear_repulsion = _integrals_cpp.calculate_ao_integrals(basis_set, molecule, eri_thresh, progress_callback)
        
        n = len(basis_set.cgtos)
        overlap = np.array(overlap).reshape((n, n))
        core = np.array(core).reshape((n, n))
        eri = np.array(eri).reshape((n, n, n, n))
        
    elif backend == "python":
        
        cgtos = basis_set.cgtos
        atoms = molecule.atoms

        overlap = calculate_S(cgtos, progress_callback=progress_callback)
        core = calculate_h(cgtos, atoms, progress_callback=progress_callback)
        eri = calculate_eri(cgtos, eri_thresh=eri_thresh, progress_callback=progress_callback)
        nuclear_repulsion = calculate_nuc_E(atoms)
    else:
        raise ValueError(f"Unknown backend '{backend}'. Supported backends are 'cpp' and 'python'.")
    
    return AOIntegrals(
        overlap=overlap,
        core=core,
        eri=eri,
        nuclear_repulsion=nuclear_repulsion
    )

def calculate_eri(cgtos: list[ContractedGaussian], eri_thresh: float = 1e-10, progress_callback: Callable[[str, int, int], None] | None = None) -> np.ndarray:
    n = len(cgtos)
    eri = np.zeros((n, n, n, n), dtype=np.float64)
    
    pairs = [(i ,j) for i in range(n) for j in range(i + 1)]
    
    npair = len(pairs)
    total = npair * (npair + 1) // 2
    bounds = np.zeros(npair)

    for i in range(n):
        for j in range(i + 1):
            pij = pair_index(i, j)
            bounds[pij] = np.sqrt(abs(twoel_chem_cgto(cgtos[i], cgtos[j], cgtos[i], cgtos[j])))
            report_progress("schwarz", pij + 1, npair, progress_callback)
            
    report_progress("schwarz", npair, npair, progress_callback)
    
    completed = 0
    
    for pij, (i, j) in enumerate(pairs):
        for pkl in range(pij + 1):
            k, l = pairs[pkl]
            completed += 1

            if bounds[pij] * bounds[pkl] >= eri_thresh:
                value = twoel_phys_cgto(cgtos[i], cgtos[k], cgtos[j], cgtos[l])

                eri[i, k, j, l] = value
                eri[j, k, i, l] = value
                eri[i, l, j, k] = value
                eri[j, l, i, k] = value
                eri[k, i, l, j] = value
                eri[l, i, k, j] = value
                eri[k, j, l, i] = value
                eri[l, j, k, i] = value
                            
            report_progress("eri", completed, total, progress_callback)
    
    report_progress("eri", total, total, progress_callback)
    
    return eri

def calculate_h(cgtos: list[ContractedGaussian], atoms: list[Atom], progress_callback: Callable[[str, int, int], None] | None = None) -> np.ndarray:
    
    H = np.zeros((len(cgtos), len(cgtos)))

    for i, A in enumerate(cgtos):
        for j, B in enumerate(cgtos):

            H[i][j] = kinetic_cgto(A, B)

            for atom in atoms:
                Z = atom.atomic_number
                coor = atom.position

                H[i][j] += -Z*nucatr_cgto(A, B, coor)
                
            report_progress("core", i*len(cgtos) + j + 1, len(cgtos)*len(cgtos), progress_callback)
    
    report_progress("core", len(cgtos)*len(cgtos), len(cgtos)*len(cgtos), progress_callback)
    
    return H

def calculate_S(cgtos: list[ContractedGaussian], progress_callback: Callable[[str, int, int], None] | None = None):

    S = np.zeros((len(cgtos), len(cgtos)))

    for i, A in enumerate(cgtos):
        for j, B in enumerate(cgtos):
            S[i][j] = overlap_cgto(A, B)
            report_progress("overlap", i*len(cgtos) + j + 1, len(cgtos)*len(cgtos), progress_callback)

    report_progress("overlap", len(cgtos)*len(cgtos), len(cgtos)*len(cgtos), progress_callback)
    
    return S

def calculate_nuc_E(atoms: list[Atom]) -> float:

    Enuc = 0.0
    for a in range(len(atoms)):
        Za = atoms[a].atomic_number
        Ra = atoms[a].position
        for b in range(a + 1, len(atoms)):
            Zb = atoms[b].atomic_number
            Rb = atoms[b].position
            Rab = np.linalg.norm(Ra - Rb)
            if Rab < 1e-12:
                raise ValueError("Two nuclei are at the same position (R_AB ~ 0).")
            Enuc += Za * Zb / Rab
    
    return Enuc