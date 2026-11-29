import numpy as np
from dataclasses import dataclass, field

from .gaussian import ContractedGaussian

@dataclass(frozen=True, slots=True)
class Atom:
    atomic_number: int
    position: np.ndarray
    
    #Only used for numerical integration by the grid_integration module
    r_m: float = 1.0
    
    def distance_to(self, other: Atom) -> float:
        return np.linalg.norm(self.position - other.position)

@dataclass(frozen=True, slots=True)
class Molecule:
    atoms: list[Atom]
    charge: int = 0
    multiplicity: int = 1
    
    @property
    def num_electrons(self) -> int:
        total_electrons = sum(atom.atomic_number for atom in self.atoms)
        return total_electrons - self.charge
    
@dataclass(frozen=True, slots=True)
class SCFOptions:
    max_iterations: int = 100
    damping_factor: float = 0.0
    energy_tolerance: float = 1e-6
    density_tolerance: float = 1e-6
    
@dataclass(frozen=True, slots=True)
class SCFResult:
    converged: bool
    iterations: int
    electronic_energy: float
    total_energy: float
    density: np.ndarray
    fock: np.ndarray
    orbital_energies: np.ndarray
    coefficients: np.ndarray
    
@dataclass
class BasisSet:
    cgtos: list[ContractedGaussian] = field(default_factory=list)

    def add_cgto(self, cgto: ContractedGaussian) -> None:
        self.cgtos.append(cgto)
        
@dataclass
class AOIntegrals:
    overlap: np.ndarray
    core: np.ndarray
    eri: np.ndarray
    nuclear_repulsion: float