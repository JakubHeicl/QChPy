from ..models import Atom

import numpy as np

def orbital_1s(atom: Atom, x: np.ndarray) -> float:
    r = np.linalg.norm(x - atom.position)
    return np.sqrt(1/np.pi)*np.exp(-r)  

def bonding_orbital_1s(atom1: Atom, atom2: Atom, x: np.ndarray) -> float:
    R = np.linalg.norm(atom1.position - atom2.position)
    S = np.exp(-R) * (1 + R + R**2/3)
    
    norm_factor = 1 / np.sqrt(2 * (1 + S))
    
    return norm_factor * (orbital_1s(atom1, x) + orbital_1s(atom2, x))

def antibonding_orbital_1s(atom1: Atom, atom2: Atom, x: np.ndarray) -> float:
    R = np.linalg.norm(atom1.position - atom2.position)
    S = np.exp(-R) * (1 + R + R**2/3)
    
    norm_factor = 1 / np.sqrt(2 * (1 - S))
    
    return norm_factor * (orbital_1s(atom1, x) - orbital_1s(atom2, x))

def rho_bonding_1s(atom1: Atom, atom2: Atom, x: np.ndarray) -> float:
    psi = bonding_orbital_1s(atom1, atom2, x)
    return psi**2

def rho_antibonding_1s(atom1: Atom, atom2: Atom, x: np.ndarray) -> float:
    psi = antibonding_orbital_1s(atom1, atom2, x)
    return psi**2

def rho_h2_plus(atom1: Atom, atom2: Atom, x: np.ndarray) -> float:
    psi_bonding = bonding_orbital_1s(atom1, atom2, x)
    return psi_bonding**2

def rho_h2(atom1: Atom, atom2: Atom, x: np.ndarray) -> float:
    psi_bonding = bonding_orbital_1s(atom1, atom2, x)
    return 2 * psi_bonding**2

def rho_h2_minus(atom1: Atom, atom2: Atom, x: np.ndarray) -> float:
    psi_bonding = bonding_orbital_1s(atom1, atom2, x)
    psi_antibonding = antibonding_orbital_1s(atom1, atom2, x)
    
    return 2 * psi_bonding**2 + psi_antibonding**2