from typing import Callable
import numpy as np
from numba import njit

from ..models import Atom, Molecule
from .quadratures import gauss_chebyshev_quadrature, lebedev_quadrature
from .atom_weights import becke_weight

@njit(cache=True)
def _grid_kernel(
    atom_positions: np.ndarray,
    r_ms: np.ndarray,
    N_r: int,
    directions: np.ndarray,
    angular_weights: np.ndarray,
    internuclear_distances: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    
    number_of_atoms = len(atom_positions)
    N_omega = len(directions)
    number_of_points = number_of_atoms * N_r * N_omega

    points = np.empty((number_of_points, 3), dtype=np.float64)
    weights = np.empty(number_of_points, dtype=np.float64)
    point = np.empty(3, dtype=np.float64)
    point_distances = np.empty(number_of_atoms, dtype=np.float64)
    
    for i in range(number_of_atoms):
        atom = atom_positions[i]
        r_m = r_ms[i]
        
        rs, radial_weights = gauss_chebyshev_quadrature(N_r, r_m)
        
        for j, r in enumerate(rs):
            for k, direction in enumerate(directions):
                point[0] = atom[0] + r*direction[0]
                point[1] = atom[1] + r*direction[1]
                point[2] = atom[2] + r*direction[2]
                
                point_index = i*N_r*N_omega + j*N_omega + k

                points[point_index] = point
                weights[point_index] = radial_weights[j] * angular_weights[k] * becke_weight(i, atom_positions, internuclear_distances, point, point_distances)
                
    
    return points, weights
    
def molecular_grid(atom_list: list[Atom], N_r: int, N_omega: int) -> tuple[np.ndarray, np.ndarray]:
    
    if not atom_list:
        raise ValueError("At least one atom is required.")

    atom_positions = np.ascontiguousarray(np.array([atom.position for atom in atom_list], dtype=np.float64))
    r_ms = np.ascontiguousarray(np.array([atom.r_m for atom in atom_list], dtype=np.float64))

    displacement = atom_positions[:, np.newaxis, :] - atom_positions[np.newaxis, :, :]
    internuclear_distances = np.linalg.norm(displacement, axis=2)

    duplicate_atoms = internuclear_distances == 0.0
    np.fill_diagonal(duplicate_atoms, False)
    
    if np.any(duplicate_atoms):
        raise ValueError("Atoms cannot occupy the same position.")
    
    directions, angular_weights = lebedev_quadrature(N_omega)
    directions = np.ascontiguousarray(directions, dtype=np.float64)
    angular_weights = np.ascontiguousarray(angular_weights, dtype=np.float64)

    points, weights = _grid_kernel(atom_positions, r_ms, N_r, directions, angular_weights, internuclear_distances)
    
    return points, weights

def integral(function: Callable[[np.ndarray], float], molecule: Molecule | list[Atom], N_r: int, N_omega: int) -> float:
    
    if isinstance(molecule, list):
        atoms = molecule
    else:
        atoms = molecule.atoms
    
    points, weights = molecular_grid(atoms, N_r, N_omega)

    if len(points) != len(weights):
        raise ValueError("Points and weights must have the same length.")

    values = np.fromiter((function(point) for point in points), dtype=np.float64, count=len(points))
    result = np.dot(weights, values)
    
    return float(result)
    
