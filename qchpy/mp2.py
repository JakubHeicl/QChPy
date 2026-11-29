import numpy as np

def mp2(eri_a_mo: np.ndarray, eps: np.ndarray, num_electrons: int) -> float:
    
    eps_occ = eps[:num_electrons]
    eps_virt = eps[num_electrons:]
    
    g_abrs = eri_a_mo[:num_electrons, :num_electrons, num_electrons:, num_electrons:]

    energy = 0.0
    
    for a in range(num_electrons):
        for b in range(num_electrons):
            for r in range(len(eps_virt)):
                for s in range(len(eps_virt)):
                    denom = eps_occ[a] + eps_occ[b] - eps_virt[r] - eps_virt[s]
                    energy += g_abrs[a, b, r, s] ** 2 / denom
    
    return 0.25 * energy