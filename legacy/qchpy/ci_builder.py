import numpy as np
from tqdm import tqdm

def dets_fci(n_orb, n_elec):
    dets = []

    for i in tqdm(range(1 << n_orb), desc="Generating determinants for FCI", smoothing=0.1):
        if i.bit_count() == n_elec:
            dets.append(i)

    return dets

def dets_cisd(n_orb, n_elec):
    dets = []

    found_ground = False
    for i in tqdm(range(1 << n_orb), desc="Generating determinants for CISD", smoothing=0.1):
        if i.bit_count() == n_elec:
            if not found_ground:
                dets.append(i)
                found_ground = True
                continue
            if (i ^ dets[0]).bit_count() == 2:
                dets.append(i)
            elif (i ^ dets[0]).bit_count() == 4:
                dets.append(i)
            else:
                continue

    return dets

def occ_indices(det, n_orb):
    return [p for p in range(n_orb) if (det >> p) & 1]

def annihilate(det: int, q: int):
    """Returns (phase, new_det) or (0, None) if not possible."""
    if not ((det >> q) & 1):
        return 0, None
    mask = (1 << q) - 1
    n_left = (det & mask).bit_count()
    phase = -1 if (n_left % 2) else 1
    new_det = det ^ (1 << q)
    return phase, new_det

def create(det: int, p: int):
    """Returns (phase, new_det) or (0, None) if not possible."""
    if (det >> p) & 1:
        return 0, None
    mask = (1 << p) - 1
    n_left = (det & mask).bit_count()
    phase = -1 if (n_left % 2) else 1
    new_det = det | (1 << p)
    return phase, new_det

def apply_a_dag_a(det: int, p: int, q: int):
    s1, d1 = annihilate(det, q)
    if s1 == 0:
        return 0, None
    s2, d2 = create(d1, p)
    if s2 == 0:
        return 0, None
    return s1 * s2, d2

def apply_a_dag_a_dag_a_a(det: int, p: int, q: int, r: int, s: int):
    s1, d1 = annihilate(det, r)
    if s1 == 0:
        return 0, None
    s2, d2 = annihilate(d1, s)
    if s2 == 0:
        return 0, None
    s3, d3 = create(d2, q)
    if s3 == 0:
        return 0, None
    s4, d4 = create(d3, p)
    if s4 == 0:
        return 0, None
    return s1 * s2 * s3 * s4, d4

def build_ci_hamiltonian_bruteforce(h_mol, g_mol, dets, n_orb, n_elec):
    """
    h_mol[p,q] ... one-electron integrals with the convention for sum_{pq} h_{pq} a_p^† a_q
    g_mol[p,q,r,s] ... two-electron integrals with the convention for
                       1/2 sum_{pqrs} g_{pqrs} a_p^† a_q^† a_s a_r
    """
    det_index = {det: i for i, det in enumerate(dets)}
    ndet = len(dets)

    H = np.zeros((ndet, ndet), dtype=np.float32)

    bar = tqdm(total=ndet, desc="Building FCI Hamiltonian", smoothing=0.1)

    for j, det in enumerate(dets):
        for p in range(n_orb):
            for q in range(n_orb):
                phase, new_det = apply_a_dag_a(det, p, q)
                if phase != 0:
                    i = det_index[new_det]
                    H[i, j] += h_mol[p, q] * phase

        for p in range(n_orb):
            for q in range(n_orb):
                for r in range(n_orb):
                    for s in range(n_orb):
                        phase, new_det = apply_a_dag_a_dag_a_a(det, p, q, r, s)
                        if phase != 0:
                            i = det_index[new_det]
                            H[i, j] += 0.5 * g_mol[p, q, r, s] * phase

        bar.update(1)

    return H
