import numpy as np
from scipy.special import gamma, gammainc
from dataclasses import dataclass

@dataclass
class Atom:
    Z: int
    coor: np.ndarray

@dataclass
class Molecule:
    atoms: list[Atom]
    n_elec: int

_SYMBOLS = [
    "X",
    "H","He",
    "Li","Be","B","C","N","O","F","Ne",
    "Na","Mg","Al","Si","P","S","Cl","Ar",
    "K","Ca","Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn",
    "Ga","Ge","As","Se","Br","Kr",
    "Rb","Sr","Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd",
    "In","Sn","Sb","Te","I","Xe",
    "Cs","Ba","La","Ce","Pr","Nd","Pm","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu",
    "Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg",
    "Tl","Pb","Bi","Po","At","Rn",
    "Fr","Ra","Ac","Th","Pa","U","Np","Pu","Am","Cm","Bk","Cf","Es","Fm","Md","No","Lr",
    "Rf","Db","Sg","Bh","Hs","Mt","Ds","Rg","Cn",
    "Nh","Fl","Mc","Lv","Ts","Og"
]

SYMBOL_TO_Z = {s: i for i, s in enumerate(_SYMBOLS) if s != "X"}
Z_TO_SYMBOL = {v: k for k, v in SYMBOL_TO_Z.items()}

ANGSTROM_TO_BOHR = 1.8897261254535

def cartesian_tuples(l) -> list[tuple[int, int, int]]:

    out = []

    for i in range(l, -1, -1):
        for j in range(l-i, -1, -1):
            out.append((i, j, l-i-j))

    return out

def norm2(v: np.ndarray) -> float:
    return np.dot(v, v)

def F_n(n: float, x: float, eps: float = 1e-12) -> float:
    """
    :param x: x
    :type x: float
    :param n: n
    :type n: float
    :return: Returns the Boys function of x of the order of n F_n(x) using the gamma functions definition
    :rtype: float
    """
    if x < 0.0:
        x = 0.0

    if x < eps:
        return (1.0/(2*n + 1) - x/(2*n + 3) + x*x/(2.0*(2*n + 5)) - x*x*x/(6.0*(2*n + 7)))

    return gamma(n+0.5)*gammainc(n+0.5, x)/(2*x**(n+0.5))

def double_factorial(n: int) -> int:
    if n <= 0:
        return 1
    out = 1
    k = n
    while k > 0:
        out *= k
        k -= 2
    return out

def read_xyz(filename: str, to_bohr: bool = True) -> list[Atom]:
    """
    :param filename: Filename of the .xyz file
    :type filename: str
    :return: Returns a list of Atom objects from a given .xyz file
    :rtype: list[Atom]
    """

    assert filename.endswith(".xyz"), "File has to be in a format of .xyz!"

    atoms = []
    
    with open(filename, "r") as file:

        lines = file.readlines()
        try:
            number_of_atoms = float(lines[0].split()[0])
        except:
            raise RuntimeError("File is not in a good format")
        
        for line in lines[2:]:
            
            content = line.strip().split()

            Z = SYMBOL_TO_Z.get(content[0])

            if Z is None:
                raise ValueError(f"Unknown element symbol in XYZ: {content[0]}")

            coors = np.array([float(content[1]),
                              float(content[2]),
                              float(content[3])])
            
            if to_bohr:
                coors *= ANGSTROM_TO_BOHR

            atoms.append(Atom(Z, coors))

        if len(atoms) != number_of_atoms:
            raise RuntimeError(f"Number of atoms in the file does not match the number specified in the first line: {len(atoms)} vs {number_of_atoms}")
            
    return atoms