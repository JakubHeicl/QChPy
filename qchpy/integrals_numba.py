from numba import njit, prange
import numpy as np


@njit(nopython=True)
def double_factorial(n: int) -> int:
    if n <= 0:
        return 1
    out = 1
    k = n
    while k > 0:
        out *= k
        k -= 2
    return out

@njit(parallel=True, nopython=True)
def calc_prim_norms(alphas: np.ndarray, angs: np.ndarray) -> np.ndarray:
    
    #alphas: shape (nprimitive,)
    #angs: shape (nprimitive, 3)
    
    shape = alphas.shape[0]
    
    norms = np.zeros(shape)
    
    for i in prange(shape):
        
        alpha = alphas[i]
        ii, jj, kk = angs[i]
    
        denom = double_factorial(2 * ii - 1) * double_factorial(2 * jj - 1) * double_factorial(2 * kk - 1)
        pref = (2 * alpha / np.pi) ** (3 / 4)
        ang_part = (4 * alpha) ** ((ii + jj + kk) / 2) / np.sqrt(denom)
        
        norms[i] = float(pref * ang_part)

    return norms

@njit(parallel=True, nopython=True)
def calc_products(alphas: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    
    shape = alphas.shape[0]
    
    ps = np.zeros((shape, shape))
    mus = np.zeros((shape, shape))
    
    P_centers = np.zeros((shape, shape, 3))
    Rs = np.zeros((shape, shape, 3))
    RPs = np.zeros((shape, shape, 3))
    
    for i in prange(shape):
        for j in range(i + 1):
            p = alphas[i] + alphas[j]
            mu = alphas[i] * alphas[j] / p
            P_center = (alphas[i] * centers[i] + alphas[j] * centers[j]) / p
            R = centers[i] - centers[j]

            ps[i, j] = p
            ps[j, i] = p
            
            mus[i, j] = mu
            mus[j, i] = mu
            
            P_centers[i, j] = P_center
            P_centers[j, i] = P_center
            
            Rs[i, j] = R
            Rs[j, i] = -R
            
            RPs[i, j] = P_center - centers[i]
            RPs[j, i] = P_center - centers[j]

    return ps, mus, P_centers, Rs, RPs

@njit(nopython=True)
def S1D(i: int, j: int, mu: float, p: float, XAB: float, XPA: float) -> float:
    
    S00 = np.sqrt(np.pi / p) * np.exp(-mu * XAB * XAB)
    
    if i == 0 and j == 0:
        return S00
    
    S = np.zeros((i + j + 1, j + 1))
    
    S[0, 0] = S00
    S[1, 0] = XPA * S00
    
    for ii in range(2, i + j + 1):
        S[ii, 0] = XPA * S[ii - 1, 0] + (ii - 1) / (2 * p) * S[ii - 2, 0]
        
    for jj in range(1, j + 1):
        for ii in range(i + j - jj + 1):
            S[ii, jj] = XAB * S[ii, jj - 1] + S[ii + 1, jj - 1]
            
    return S[i, j]
  
@njit(nopython=True)
def overlap_primitive(ang_A: np.ndarray, ang_B: np.ndarray, RAB: np.ndarray, RPA: np.ndarray, mu: float, p: float, norm_A: float, norm_B: float) -> float:
    
    i, k, m = ang_A
    j, l, n = ang_B
    
    XAB, YAB, ZAB = RAB
    XPA, YPA, ZPA = RPA
    
    Sij = S1D(i, j, mu, p, XAB, XPA)
    Skl = S1D(k, l, mu, p, YAB, YPA)
    Smn = S1D(m, n, mu, p, ZAB, ZPA)
    
    return Sij * Skl * Smn * norm_A * norm_B

@njit(parallel=True, nopython=True)
def build_S_numba(nbasis: int, starts: np.ndarray, counts: np.ndarray, alphas: np.ndarray, coeffs: np.ndarray, centers: np.ndarray, angs: np.ndarray) -> np.ndarray:
    
    #starts: shape (nbasis,)
    #counts: shape (nbasis,)
    #alphas: shape (nprimitive,)
    #coeffs: shape (nprimitive,)
    #centers: shape (nprimitive, 3)
    #angs: shape (nprimitive, 3)
    
    #TODO: solve the normalization of the whole CGTO
    
    S = np.zeros((nbasis, nbasis))
    
    ps, mus, Ps, Rs, RPs = calc_products(alphas, centers)
    prim_norms = calc_prim_norms(alphas, angs)

    for i in prange(nbasis):
        for j in range(i + 1):
            
            value = 0.0
            
            for ip in range(counts[i]):
                p = starts[i] + ip
                for iq in range(counts[j]):
                    q = starts[j] + iq
                    
                    value += coeffs[p] * coeffs[q] * overlap_primitive(angs[p], angs[q], Rs[p, q], RPs[p, q], mus[p, q], ps[p, q], prim_norms[p], prim_norms[q])
                    
            S[i, j] = value
            S[j, i] = value

    return S

@njit(parallel=True, nopython=True)
def build_eri_numba(nbasis, starts, counts, alphas, coeffs, centers, lmns):
    
    eri = np.zeros((nbasis, nbasis, nbasis, nbasis))

    for mu in prange(nbasis):
        for nu in range(nbasis):
            for lam in range(nbasis):
                for sig in range(nbasis):
                    
                    value = 0.0

                    for ip in range(counts[mu]):
                        p = starts[mu] + ip
                        for iq in range(counts[nu]):
                            q = starts[nu] + iq
                            for ir in range(counts[lam]):
                                r = starts[lam] + ir
                                for is_ in range(counts[sig]):
                                    s = starts[sig] + is_

                                    pass

                    eri[mu, nu, lam, sig] = value

    return eri
