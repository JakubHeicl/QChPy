import numpy as np

from ..models import BasisSet, Molecule

def rhf_density_from_C(C, basis_set: BasisSet, molecule: Molecule):
    num_occupied = molecule.num_electrons // 2

    ao_functions = [cgto.to_function() for cgto in basis_set.cgtos]
    C_occ = C[:, :num_occupied]

    def density(x):
        ao_values = np.array([ao(x) for ao in ao_functions])
        mo_values = ao_values @ C_occ
        return 2.0 * np.sum(np.abs(mo_values) ** 2)

    return density
            
            
            
            
            
            
        
    
    