import numpy as np
from collections.abc import Callable

from ..models import SCFOptions, SCFResult

def mix_density(proposed_density: np.ndarray, previous_density: np.ndarray, damping_factor: float) -> np.ndarray:
    if damping_factor > 0.0:
         return (1.0 - damping_factor) * proposed_density + damping_factor * previous_density
    return proposed_density

def converged(energy_change: float | None, density_rms: float, energy_tolerance: float, density_tolerance: float) -> bool:
    if energy_change is not None and abs(energy_change) < energy_tolerance and density_rms < density_tolerance:
        return True
    return False

def run_scf(
    initial_density: np.ndarray,
    build_fock: Callable[[np.ndarray], np.ndarray],
    density_from_fock: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]],
    electronic_energy: Callable[[np.ndarray, np.ndarray], float],
    enuc: float,
    options: SCFOptions = SCFOptions(),
) -> SCFResult:
    
    if options.max_iterations < 1:
        raise ValueError("Maximum number of SCF iterations must be at least 1.")
    
    density = initial_density
    fock = build_fock(density)
    previous_energy: float | None = None
    
    for iteration in range(1, options.max_iterations + 1):
        _, _, proposed_density = density_from_fock(fock)
        
        next_density = mix_density(proposed_density, density, options.damping_factor)
        
        next_fock = build_fock(next_density)
        e_elec = electronic_energy(next_density, next_fock)
        e_total = e_elec + enuc
        
        density_change = next_density - density
        density_rms = np.sqrt(np.mean(np.abs(density_change)**2))
        
        energy_change = None if previous_energy is None else e_total - previous_energy
        
        if converged(energy_change, density_rms, options.energy_tolerance, options.density_tolerance):
            
            final_orbital_energies, final_coefficients, _ = density_from_fock(next_fock)
            
            return SCFResult(
                converged=True,
                iterations=iteration,
                electronic_energy=e_elec,
                total_energy=e_total,
                density=next_density,
                fock=next_fock,
                orbital_energies=final_orbital_energies,
                coefficients=final_coefficients
            )
            
        density = next_density
        fock = next_fock
        previous_energy = e_total
    
    final_orbital_energies, final_coefficients, _ = density_from_fock(fock)
    
    return SCFResult(
        converged=False,
        iterations=options.max_iterations,
        electronic_energy=e_elec,
        total_energy=e_total,
        density=density,
        fock=fock,
        orbital_energies=final_orbital_energies,
        coefficients=final_coefficients
    )