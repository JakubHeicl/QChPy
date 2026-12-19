import numpy as np
from dataclasses import dataclass, field
from functools import lru_cache
from scipy.special import gamma, gammainc
from collections.abc import Callable

def boys_function(n: float, x: float, eps: float = 1e-12) -> float:
    if x < 0.0:
        x = 0.0

    if x < eps:
        x2 = x*x
        x3 = x2*x
        n2 = 2*n
        
        absolute = 1.0/(n2 + 1) 
        linear = -x/(n2 + 3)
        quadratic = x2/(2.0*(n2 + 5))
        cubic = -x3/(6.0*(n2 + 7))
        
        return absolute + linear + quadratic + cubic
    else:
        
        nominator = gamma(n + 0.5) * gammainc(n + 0.5, x)
        denominator = 2 * x**(n + 0.5)
        
        return nominator / denominator

def double_factorial(n: int) -> int:
    if n <= 0:
        return 1
    
    result = 1
    k = n
    
    while k > 0:
        result *= k
        k -= 2
        
    return result

def primitive_norm(alpha: float, ang: tuple[int, int, int]) -> float:
    
    i, j, k = ang
    alpha = alpha
    denom = double_factorial(2 * i - 1) * double_factorial(2 * j - 1) * double_factorial(2 * k - 1)
    
    pref = (2 * alpha / np.pi) ** (3 / 4)
    ang_part = (4 * alpha) ** ((i + j + k) / 2) / np.sqrt(denom)
    
    return float(pref * ang_part)

@dataclass(slots=True)
class PrimitiveGaussian:
    
    alpha: float
    center: np.ndarray
    ang: tuple[int, int, int]
    coeff: float
    norm: float | None = None

    def __post_init__(self):
        self.norm = primitive_norm(self.alpha, self.ang)
        
    def to_function(self) -> Callable[[np.ndarray], float]:
        def function(r: np.ndarray) -> float:
            x, y, z = r - self.center
            i, j, k = self.ang
            
            return self.norm * (x**i) * (y**j) * (z**k) * np.exp(-self.alpha * np.dot(r - self.center, r - self.center))
            
        return function

@dataclass(slots=True)
class ContractedGaussian:
    
    center: np.ndarray
    ang: tuple[int, int, int]
    primitives: list[PrimitiveGaussian] = field(default_factory=list)
    norm: float | None = None
    
    primitive_functions: list[Callable[[np.ndarray], float]] = field(default_factory=list)
    
    def __post_init__(self):
        if self.primitives is not None and len(self.primitives) > 0:
            self.norm = self.compute_norm()
    
    def __str__(self):
        primitives_str = ", ".join(f"({p.coeff:12.8f}, {p.alpha:12.8f})" for p in self.primitives)
        return (
            f"[{self.center[0]:12.8f} {self.center[1]:12.8f} {self.center[2]:12.8f}], "
            f"({self.ang[0]}, {self.ang[1]}, {self.ang[2]}), "
            f"{primitives_str}\n"
        )
        
    def add_primitive(self, alpha: float, coeff: float) -> None:
        self.primitives.append(PrimitiveGaussian(alpha, self.center, self.ang, coeff))
        self.norm = self.compute_norm()  
        self.primitive_functions.append(self.primitives[-1].to_function())
        
    def compute_norm(self) -> float:
        S = 0.0
        for Ap in self.primitives:
            for Bp in self.primitives:
                if Ap is Bp:
                    S += Ap.coeff * Bp.coeff
                else:
                    S += Ap.coeff * Bp.coeff * overlap_pgto(Ap, Bp)
        return 1.0 / np.sqrt(S)
    
    def to_function(self) -> Callable[[np.ndarray], float]:
        def function(r: np.ndarray) -> float:
            value = 0.0
            for i, p in enumerate(self.primitives):
                value += p.coeff * self.primitive_functions[i](r)
            return self.norm * value
        
        return function

def product(A: PrimitiveGaussian, B: PrimitiveGaussian) -> tuple[float, float, float, np.ndarray]:
    p = A.alpha + B.alpha                      
    mu = A.alpha*B.alpha/p   
    AB = A.center - B.center                   
    RAB2 = np.dot(AB, AB)          
    P = (A.alpha*A.center+B.alpha*B.center)/p 

    return p, mu, RAB2, P

def _S1D(i: int, j: int, mu: float, p: float, Ai: float, Bi: float, Pi: float) -> float:

    if i < 0 or j < 0: 
        return 0.0
    elif i == 0 and j == 0: 
        return np.sqrt(np.pi/p)*np.exp(-mu*(Ai-Bi)**2)
    elif i > 0:
        return (Pi-Ai)*_S1D(i-1, j, mu, p, Ai, Bi, Pi) + (i-1)*_S1D(i-2, j, mu, p, Ai, Bi, Pi)/(2*p) + j*_S1D(i-1, j-1, mu, p, Ai, Bi, Pi)/(2*p)
    else:
        return (Pi-Bi)*_S1D(i, j-1, mu, p, Ai, Bi, Pi) + i*_S1D(i-1, j-1, mu, p, Ai, Bi, Pi)/(2*p) + (j-1)*_S1D(i, j-2, mu, p, Ai, Bi, Pi)/(2*p)

def _T1D(i: int, j: int, a: float, b: float, mu: float, p: float, Ai: float, Bi: float, Pi: float) -> float:
    
    if i < 0 or j < 0: 
        return 0.0
    elif i == 0 and j == 0: 
        return (a-2*a**2*((Pi-Ai)**2 + 1/(2*p)))*_S1D(0, 0, mu, p, Ai, Bi, Pi)
    elif i > 0:
        return (Pi-Ai)*_T1D(i-1, j, a, b, mu, p, Ai, Bi, Pi) + ((i-1)*_T1D(i-2, j, a, b, mu, p, Ai, Bi, Pi) + j*_T1D(i-1, j-1, a, b, mu, p, Ai, Bi, Pi))/(2*p) + b*(2*a*_S1D(i, j, mu, p, Ai, Bi, Pi) - (i-1)*_S1D(i-2, j, mu, p, Ai, Bi, Pi))/p
    else:
        return (Pi-Bi)*_T1D(i, j-1, a, b, mu, p, Ai, Bi, Pi) + (j*_T1D(i-1, j-1, a, b, mu, p, Ai, Bi, Pi) + (j-1)*_T1D(i, j-2, a, b, mu, p, Ai, Bi, Pi))/(2*p) + a*(2*b*_S1D(i, j, mu, p, Ai, Bi, Pi) - (j-1)*_S1D(i, j-1, mu, p, Ai, Bi, Pi))/p 

def overlap_pgto(A: PrimitiveGaussian, B: PrimitiveGaussian) -> float:
    """
    :param A: G_A
    :type A: PrimitiveGaussian
    :param B: G_B
    :type B: PrimitiveGaussian
    :return: Returns the value of the overlap integral between two primitive gaussians <G_A|G_B> using the Obara-Saika recursion relations
    :rtype: float
    """
    p, mu, _, P = product(A, B)

    i, k, m = A.ang
    j, l, n = B.ang

    Ax, Ay, Az = A.center
    Bx, By, Bz = B.center
    Px, Py, Pz = P

    Sij = _S1D(i, j, mu, p, Ax, Bx, Px)
    Skl = _S1D(k, l, mu, p, Ay, By, Py)
    Smn = _S1D(m, n, mu, p, Az, Bz, Pz)

    return Sij*Skl*Smn*A.norm*B.norm

def kinetic_pgto(A: PrimitiveGaussian, B: PrimitiveGaussian) -> float:
    """
    :param A: G_A
    :type A: PrimitiveGaussian
    :param B: G_B
    :type B: PrimitiveGaussian
    :return: Returns the value of the kinetic integral between two primitive gaussians -1/2*<G_A|nabla**2|G_B> using the Obara-Saika recursion relations
    :rtype: float
    """
    p, mu, _, P = product(A, B)

    a = A.alpha
    b = B.alpha

    i, k, m = A.ang
    j, l, n = B.ang

    Ax, Ay, Az = A.center
    Bx, By, Bz = B.center
    Px, Py, Pz = P

    Sij = _S1D(i, j, mu, p, Ax, Bx, Px)
    Skl = _S1D(k, l, mu, p, Ay, By, Py)
    Smn = _S1D(m, n, mu, p, Az, Bz, Pz)

    Tij = _T1D(i, j, a, b, mu, p, Ax, Bx, Px)
    Tkl = _T1D(k, l, a, b, mu, p, Ay, By, Py)
    Tmn = _T1D(m, n, a, b, mu, p, Az, Bz, Pz)

    return (Tij*Skl*Smn + Sij*Tkl*Smn + Sij*Skl*Tmn)*A.norm*B.norm

def nucatr_pgto(A: PrimitiveGaussian, B: PrimitiveGaussian, C: np.ndarray) -> float:
    """
    :param A: G_A
    :type A: PrimitiveGaussian
    :param B: G_B
    :type B: PrimitiveGaussian
    :param C: Coordinates of center C
    :type C: vec3
    :return: Returns the value of nuclear attraction integral between two primitive gaussians <G_A|1/r_C|G_B>
    :rtype: float
    """
    p, mu, RAB2, P = product(A, B)

    XPC, YPC, ZPC = P-C
    XPA, YPA, ZPA = P-A.center
    XPB, YPB, ZPB = P-B.center

    PC = P-C
    RPC2 = np.dot(PC, PC)
    Kab = np.exp(-mu*RAB2)
    base_pref = (2*np.pi/p)*Kab

    i, k, m = A.ang
    j, l, n = B.ang
    
    @lru_cache(maxsize=None)
    def theta(N, i, j, k, l, m, n) -> float:
        if min(i, j, k, l, m, n) < 0:
            return 0.0
        elif i == j == k == l == m == n == 0:
            return base_pref*boys_function(N, p*RPC2)
        
        elif i > 0:
            i -= 1
            return XPA*theta(N, i, j, k, l, m, n) + (i*theta(N, i-1, j, k, l, m, n) + j*theta(N, i, j-1, k, l, m, n))/(2*p) - XPC*theta(N+1, i, j, k, l, m, n) - (i*theta(N+1, i-1, j, k, l, m, n) + j*theta(N+1, i, j-1, k, l, m, n))/(2*p)
        elif j > 0:
            j -= 1
            return XPB*theta(N, i, j, k, l, m, n) + (i*theta(N, i-1, j, k, l, m, n) + j*theta(N, i, j-1, k, l, m, n))/(2*p) - XPC*theta(N+1, i, j, k, l, m, n) - (i*theta(N+1, i-1, j, k, l, m, n) + j*theta(N+1, i, j-1, k, l, m, n))/(2*p)
        
        elif k > 0:
            k -= 1
            return YPA*theta(N, i, j, k, l, m, n) + (k*theta(N, i, j, k-1, l, m, n) + l*theta(N, i, j, k, l-1, m, n))/(2*p) - YPC*theta(N+1, i, j, k, l, m, n) - (k*theta(N+1, i, j, k-1, l, m, n) + l*theta(N+1, i, j, k, l-1, m, n))/(2*p)
        elif l > 0:
            l -= 1
            return YPB*theta(N, i, j, k, l, m, n) + (k*theta(N, i, j, k-1, l, m, n) + l*theta(N, i, j, k, l-1, m, n))/(2*p) - YPC*theta(N+1, i, j, k, l, m, n) - (k*theta(N+1, i, j, k-1, l, m, n) + l*theta(N+1, i, j, k, l-1, m, n))/(2*p)
        
        elif m > 0:
            m -= 1
            return ZPA*theta(N, i, j, k, l, m, n) + (m*theta(N, i, j, k, l, m-1, n) + n*theta(N, i, j, k, l, m, n-1))/(2*p) - ZPC*theta(N+1, i, j, k, l, m, n) - (m*theta(N+1, i, j, k, l, m-1, n) + n*theta(N+1, i, j, k, l, m, n-1))/(2*p)
        else:
            n -= 1
            return ZPB*theta(N, i, j, k, l, m, n) + (m*theta(N, i, j, k, l, m-1, n) + n*theta(N, i, j, k, l, m, n-1))/(2*p) - ZPC*theta(N+1, i, j, k, l, m, n) - (m*theta(N+1, i, j, k, l, m-1, n) + n*theta(N+1, i, j, k, l, m, n-1))/(2*p)

    value = theta(0, i, j, k, l, m, n)
    return value*A.norm*B.norm

def twoel_chem_pgto(A: PrimitiveGaussian, B: PrimitiveGaussian, C: PrimitiveGaussian, D: PrimitiveGaussian) -> float:
    """
    :param A: G_A
    :type A: PrimitiveGaussian
    :param B: G_B
    :type B: PrimitiveGaussian
    :param C: G_C
    :type C: PrimitiveGaussian
    :param D: G_D
    :type D: PrimitiveGaussian
    :return: Returns the value of two electron integral between four primitive gaussians <G_A*G_B|1/r_12|G_C*G_D>
    :rtype: float
    """
    p, mu, RAB2, P = product(A, B)
    q, nu, RCD2, Q = product(C, D)
    alpha = (p * q) / (p + q)

    ix, iy, iz = A.ang
    jx, jy, jz = B.ang
    kx, ky, kz = C.ang
    lx, ly, lz = D.ang
    
    PQ = P - Q

    XPA, YPA, ZPA = (P - A.center)
    XPB, YPB, ZPB = (P - B.center)
    XQC, YQC, ZQC = (Q - C.center)
    XQD, YQD, ZQD = (Q - D.center)
    XPQ, YPQ, ZPQ = (PQ)
    
    RPQ2 = np.dot(PQ, PQ)
    Kab = np.exp(-mu * RAB2)
    Kcd = np.exp(-nu * RCD2)
    pre = (2 * np.pi ** (5 / 2)) / (p * q * np.sqrt(p + q))
    base_pref = Kab * Kcd * pre

    @lru_cache(maxsize=None)
    def theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) -> float:
        if min(ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) < 0:
            return 0.0
        elif ix == jx == kx == lx == iy == jy == ky == ly == iz == jz == kz == lz == 0:
            return base_pref*boys_function(N, alpha*RPQ2)
        
        elif ix > 0:
            ix -= 1
            result = XPA*theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*XPQ*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/p \
                    + ix*(theta(N, ix-1, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*theta(N+1, ix-1, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/p)/(2*p) \
                    + jx*(theta(N, ix, jx-1, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*theta(N+1, ix, jx-1, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/p)/(2*p) \
                    + kx/(2*(p+q))*theta(N+1, ix, jx, kx-1, lx, iy, jy, ky, ly, iz, jz, kz, lz) + lx/(2*(p+q))*theta(N+1, ix, jx, kx, lx-1, iy, jy, ky, ly, iz, jz, kz, lz)
            return result
        elif jx > 0:
            jx -= 1
            result = XPB*theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*XPQ*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/p \
                    + ix*(theta(N, ix-1, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*theta(N+1, ix-1, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/p)/(2*p) \
                    + jx*(theta(N, ix, jx-1, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*theta(N+1, ix, jx-1, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/p)/(2*p) \
                    + kx/(2*(p+q))*theta(N+1, ix, jx, kx-1, lx, iy, jy, ky, ly, iz, jz, kz, lz) + lx/(2*(p+q))*theta(N+1, ix, jx, kx, lx-1, iy, jy, ky, ly, iz, jz, kz, lz)
            return result
        elif kx > 0:
            kx -= 1
            result = XQC*theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) + alpha*XPQ*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/q \
                    + kx*(theta(N, ix, jx, kx-1, lx, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*theta(N+1, ix, jx, kx-1, lx, iy, jy, ky, ly, iz, jz, kz, lz)/q)/(2*q) \
                    + lx*(theta(N, ix, jx, kx, lx-1, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*theta(N+1, ix, jx, kx, lx-1, iy, jy, ky, ly, iz, jz, kz, lz)/q)/(2*q) \
                    + ix/(2*(p+q))*theta(N+1, ix-1, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) + jx/(2*(p+q))*theta(N+1, ix, jx-1, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)
            return result
        elif lx > 0:
            lx -= 1
            result = XQD*theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) + alpha*XPQ*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/q \
                    + kx*(theta(N, ix, jx, kx-1, lx, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*theta(N+1, ix, jx, kx-1, lx, iy, jy, ky, ly, iz, jz, kz, lz)/q)/(2*q) \
                    + lx*(theta(N, ix, jx, kx, lx-1, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*theta(N+1, ix, jx, kx, lx-1, iy, jy, ky, ly, iz, jz, kz, lz)/q)/(2*q) \
                    + ix/(2*(p+q))*theta(N+1, ix-1, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) + jx/(2*(p+q))*theta(N+1, ix, jx-1, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)
            return result
        
        elif iy > 0:
            iy -= 1
            result = YPA*theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*YPQ*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/p \
                    + iy*(theta(N, ix, jx, kx, lx, iy-1, jy, ky, ly, iz, jz, kz, lz) - alpha*theta(N+1, ix, jx, kx, lx, iy-1, jy, ky, ly, iz, jz, kz, lz)/p)/(2*p) \
                    + jy*(theta(N, ix, jx, kx, lx, iy, jy-1, ky, ly, iz, jz, kz, lz) - alpha*theta(N+1, ix, jx, kx, lx, iy, jy-1, ky, ly, iz, jz, kz, lz)/p)/(2*p) \
                    + ky/(2*(p+q))*theta(N+1, ix, jx, kx, lx, iy, jy, ky-1, ly, iz, jz, kz, lz) + ly/(2*(p+q))*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly-1, iz, jz, kz, lz)
            return result
        elif jy > 0:
            jy -= 1
            result = YPB*theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*YPQ*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/p \
                    + iy*(theta(N, ix, jx, kx, lx, iy-1, jy, ky, ly, iz, jz, kz, lz) - alpha*theta(N+1, ix, jx, kx, lx, iy-1, jy, ky, ly, iz, jz, kz, lz)/p)/(2*p) \
                    + jy*(theta(N, ix, jx, kx, lx, iy, jy-1, ky, ly, iz, jz, kz, lz) - alpha*theta(N+1, ix, jx, kx, lx, iy, jy-1, ky, ly, iz, jz, kz, lz)/p)/(2*p) \
                    + ky/(2*(p+q))*theta(N+1, ix, jx, kx, lx, iy, jy, ky-1, ly, iz, jz, kz, lz) + ly/(2*(p+q))*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly-1, iz, jz, kz, lz)
            return result
        elif ky > 0:
            ky -= 1
            result = YQC*theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) + alpha*YPQ*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/q \
                    + ky*(theta(N, ix, jx, kx, lx, iy, jy, ky-1, ly, iz, jz, kz, lz) - alpha*theta(N+1, ix, jx, kx, lx, iy, jy, ky-1, ly, iz, jz, kz, lz)/q)/(2*q) \
                    + ly*(theta(N, ix, jx, kx, lx, iy, jy, ky, ly-1, iz, jz, kz, lz) - alpha*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly-1, iz, jz, kz, lz)/q)/(2*q) \
                    + iy/(2*(p+q))*theta(N+1, ix, jx, kx, lx, iy-1, jy, ky, ly, iz, jz, kz, lz) + jy/(2*(p+q))*theta(N+1, ix, jx, kx, lx, iy, jy-1, ky, ly, iz, jz, kz, lz)
            return result
        elif ly > 0:
            ly -= 1
            result = YQD*theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) + alpha*YPQ*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/q \
                    + ky*(theta(N, ix, jx, kx, lx, iy, jy, ky-1, ly, iz, jz, kz, lz) - alpha*theta(N+1, ix, jx, kx, lx, iy, jy, ky-1, ly, iz, jz, kz, lz)/q)/(2*q) \
                    + ly*(theta(N, ix, jx, kx, lx, iy, jy, ky, ly-1, iz, jz, kz, lz) - alpha*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly-1, iz, jz, kz, lz)/q)/(2*q) \
                    + iy/(2*(p+q))*theta(N+1, ix, jx, kx, lx, iy-1, jy, ky, ly, iz, jz, kz, lz) + jy/(2*(p+q))*theta(N+1, ix, jx, kx, lx, iy, jy-1, ky, ly, iz, jz, kz, lz)
            return result
        
        elif iz > 0:
            iz -= 1
            result = ZPA*theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*ZPQ*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/p \
                    + iz*(theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz-1, jz, kz, lz) - alpha*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz-1, jz, kz, lz)/p)/(2*p) \
                    + jz*(theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz-1, kz, lz) - alpha*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz-1, kz, lz)/p)/(2*p) \
                    + kz/(2*(p+q))*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz-1, lz) + lz/(2*(p+q))*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz-1)
            return result
        elif jz > 0:
            jz -= 1
            result = ZPB*theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) - alpha*ZPQ*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/p \
                    + iz*(theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz-1, jz, kz, lz) - alpha*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz-1, jz, kz, lz)/p)/(2*p) \
                    + jz*(theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz-1, kz, lz) - alpha*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz-1, kz, lz)/p)/(2*p) \
                    + kz/(2*(p+q))*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz-1, lz) + lz/(2*(p+q))*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz-1)
            return result
        elif kz > 0:
            kz -= 1
            result = ZQC*theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) + alpha*ZPQ*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/q \
                    + kz*(theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz-1, lz) - alpha*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz-1, lz)/q)/(2*q) \
                    + lz*(theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz-1) - alpha*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz-1)/q)/(2*q) \
                    + iz/(2*(p+q))*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz-1, jz, kz, lz) + jz/(2*(p+q))*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz-1, kz, lz)
            return result
        else:
            lz -= 1
            result = ZQD*theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz) + alpha*ZPQ*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)/q \
                    + kz*(theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz-1, lz) - alpha*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz-1, lz)/q)/(2*q) \
                    + lz*(theta(N, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz-1) - alpha*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz-1)/q)/(2*q) \
                    + iz/(2*(p+q))*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz-1, jz, kz, lz) + jz/(2*(p+q))*theta(N+1, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz-1, kz, lz)
            return result

    value = theta(0, ix, jx, kx, lx, iy, jy, ky, ly, iz, jz, kz, lz)
    return value * A.norm * B.norm * C.norm * D.norm

def twoel_phys_pgto(A: PrimitiveGaussian, B: PrimitiveGaussian, C: PrimitiveGaussian, D: PrimitiveGaussian) -> float:
    
    return twoel_chem_pgto(A, C, B, D)

def overlap_cgto(A: ContractedGaussian, B: ContractedGaussian) -> float:

    S = 0

    for Ap in A.primitives:
        for Bp in B.primitives:
            S += Ap.coeff*Bp.coeff*overlap_pgto(Ap, Bp)

    return S*A.norm*B.norm

def kinetic_cgto(A: ContractedGaussian, B: ContractedGaussian) -> float:

    T = 0

    for Ap in A.primitives:
        for Bp in B.primitives:
            T += Ap.coeff*Bp.coeff*kinetic_pgto(Ap, Bp)

    return T*A.norm*B.norm

def nucatr_cgto(A: ContractedGaussian, B: ContractedGaussian, C: np.ndarray) -> float:

    N = 0

    for Ap in A.primitives:
        for Bp in B.primitives:
            N += Ap.coeff*Bp.coeff*nucatr_pgto(Ap, Bp, C)

    return N*A.norm*B.norm

def twoel_chem_cgto(A: ContractedGaussian, B: ContractedGaussian, C: ContractedGaussian, D: ContractedGaussian) -> float:

    E = 0

    for Ap in A.primitives:
        for Bp in B.primitives:
            for Cp in C.primitives:
                for Dp in D.primitives:
                    E += Ap.coeff*Bp.coeff*Cp.coeff*Dp.coeff*twoel_chem_pgto(Ap, Bp, Cp, Dp)

    return E*A.norm*B.norm*C.norm*D.norm

def twoel_phys_cgto(A: ContractedGaussian, B: ContractedGaussian, C: ContractedGaussian, D: ContractedGaussian) -> float:

    return twoel_chem_cgto(A, C, B, D)