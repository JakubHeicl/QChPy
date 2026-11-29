from __future__ import annotations
import numpy as np
from numba import njit

@njit(cache=True)
def polynomial(mu: float):
    return 0.5*(3*mu - mu**3)

@njit(cache=True)
def polynomial_iter(mu: float, n: int):
    result = mu
    
    for i in range(n):
        result = polynomial(result)
        
    return result

@njit(cache=True)
def mu(atom_A: np.ndarray, atom_B: np.ndarray, r: np.ndarray) -> float:
    R_AB = atom_A - atom_B
    R_AB_norm = np.linalg.norm(R_AB)
    
    if R_AB_norm == 0:
        raise ValueError("Atoms A and B cannot occupy the same position.")
    
    r_A = r - atom_A
    r_B = r - atom_B
    
    r_A_norm = np.linalg.norm(r_A)
    r_B_norm = np.linalg.norm(r_B)
    
    return (r_A_norm - r_B_norm) / R_AB_norm

@njit(cache=True)
def smooth_cutoff(atom_A: np.ndarray, atom_B: np.ndarray, r: np.ndarray, n: int = 3) -> float:
    mu_ = mu(atom_A, atom_B, r)
    
    return 0.5*(1 - polynomial_iter(mu_, n))

@njit(cache=True)
def smooth_product(atom_index: int, point_distances: np.ndarray, internuclear_distances: np.ndarray, n: int = 3) -> float:
    product = 1.0

    for other_index in range(len(point_distances)):
        if other_index != atom_index:
            mu_ = (point_distances[atom_index] - point_distances[other_index]) / internuclear_distances[atom_index, other_index]
            product *= 0.5*(1 - polynomial_iter(mu_, n))
    
    return product

@njit(cache=True)
def becke_weight(atom_index: int, atom_positions: np.ndarray, internuclear_distances: np.ndarray, r: np.ndarray, point_distances: np.ndarray, n: int = 3) -> float:
    number_of_atoms = len(atom_positions)

    for i in range(number_of_atoms):
        dx = r[0] - atom_positions[i, 0]
        dy = r[1] - atom_positions[i, 1]
        dz = r[2] - atom_positions[i, 2]
        point_distances[i] = np.sqrt(dx*dx + dy*dy + dz*dz)

    denominator = 0.0
    numerator = 0.0

    for center_index in range(number_of_atoms):
        product = smooth_product(center_index, point_distances, internuclear_distances, n)
        denominator += product
        
        if center_index == atom_index:
            numerator = product

    return numerator / denominator
