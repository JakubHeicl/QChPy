from pathlib import Path
import numpy as np
from dataclasses import dataclass

from .scf import scf_ghf, scf_rhf
from .utils import read_xyz, Molecule
from .basis_set import build_basis_set
from .gaussian_calc import ContractedGaussian
from .integrals import AOIntegrals, build_ao_integrals

@dataclass
class RHFResult:
    converged: bool
    iteration: int
    E_tot: float
    E_elec: float
    eps: np.ndarray
    C: np.ndarray

@dataclass
class GHFResult:
    converged: bool
    iteration: int
    E_tot: float
    E_elec: float
    eps: np.ndarray
    C: np.ndarray
    
def rhf(cgtos: list[ContractedGaussian], mol: Molecule, ao_integrals: AOIntegrals,
        maxiter: int = 50, 
        damping: float = 0.1, 
        e_tol: float = 1e-8, 
        p_rms_tol: float = 1e-6) -> RHFResult:
    
    n_elec = mol.n_elec

    if n_elec % 2 != 0:
        raise ValueError("Number of electrons must be even for RHF")

    eri = ao_integrals.eri
    S = ao_integrals.S
    H = ao_integrals.H
    enuc = ao_integrals.enuc

    converged, iteration, E_tot, E_elec, eps, C = scf_rhf(H, S, eri, enuc, n_elec, maxiter, damping, e_tol, p_rms_tol)
    return RHFResult(converged=converged, iteration=iteration, E_tot=E_tot, E_elec=E_elec, eps=eps, C=C)

def ghf(cgtos: list[ContractedGaussian], mol: Molecule, ao_integrals: AOIntegrals,
        maxiter: int = 50,
        damping: float = 0.1,
        e_tol: float = 1e-8,
        p_rms_tol: float = 1e-6) -> GHFResult:
    
    eri = ao_integrals.eri
    S = ao_integrals.S
    H = ao_integrals.H
    enuc = ao_integrals.enuc

    converged, iteration, E_tot, E_elec, eps, C = scf_ghf(H, S, eri, enuc, mol.n_elec, maxiter, damping, e_tol, p_rms_tol)
    return GHFResult(converged=converged, iteration=iteration, E_tot=E_tot, E_elec=E_elec, eps=eps, C=C)

def prepare_hf(xyz_filename: Path, basis_type: str, n_elec: int = None):

    atoms = read_xyz(xyz_filename)

    if n_elec is None:
        n_elec = sum(atom.Z for atom in atoms)

    basis = build_basis_set(atoms, basis_type)

    mol = Molecule(atoms=atoms, n_elec=n_elec)

    return basis, mol