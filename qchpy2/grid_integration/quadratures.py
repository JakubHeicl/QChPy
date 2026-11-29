import numpy as np
from importlib.resources import files
from numba import njit

SUPPORTED_LEBEDEV_GRIDS = (50, 110, 194, 1454)

@njit(cache=True)
def gauss_chebyshev_quadrature(N_r: int, r_m: float) -> tuple[np.ndarray, np.ndarray]:
    
    thetas = [i*np.pi/(N_r+1) for i in range(1, N_r+1)]
    thetas = np.array(thetas)
    
    xs = np.cos(thetas)
    rs = r_m*((1+xs)/(1-xs))
    
    radial_weights = (2*np.pi*r_m**3)/(N_r+1)*np.sin(thetas)*(1+xs)**2/(1-xs)**4
    
    return rs, radial_weights

def lebedev_quadrature(N_omega: int) -> tuple[np.ndarray, np.ndarray]:
    if N_omega not in SUPPORTED_LEBEDEV_GRIDS:
        raise ValueError(f"Unsupported Lebedev grid: {N_omega}. Available: {SUPPORTED_LEBEDEV_GRIDS}")

    filename = f"lebedev_{N_omega:03d}.npz"
    path = files("qchpy2.grid_integration").joinpath("data", filename)

    with np.load(path) as grid:
        directions = grid["directions"]
        weights = grid["weights"]

    return directions, weights
