import numpy as np
from pathlib import Path

from .models import Atom, Molecule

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

ANGSTROM_TO_BOHR = 1.8897261254535

TO_Z = {s: i for i, s in enumerate(_SYMBOLS) if s != "X"}
TO_SYMBOL = {v: k for k, v in TO_Z.items()}

def load_molecule_from_xyz(path: Path | str, charge: int = 0, multiplicity: int = 1, to_bohr: bool = True) -> Molecule:
    """
    :param path: Path to the .xyz file
    :type path: Path
    :param charge: Total charge of the molecule
    :type charge: int
    :param multiplicity: Multiplicity of the molecule
    :type multiplicity: int
    :param to_bohr: Whether to convert coordinates to Bohr units
    :type to_bohr: bool
    :return: Returns a Molecule object containing the atoms and their coordinates
    :rtype: Molecule
    """
    
    if isinstance(path, str):
        path = Path(path)

    if path.suffix != ".xyz":
        raise ValueError("File has to be in a format of .xyz!")

    atoms = []
    
    with open(path, "r") as file:

        lines = file.readlines()
        try:
            number_of_atoms = float(lines[0].split()[0])
        except:
            raise RuntimeError("The first line of the .xyz file has to contain the number of atoms in the molecule!")
        
        for line in lines[2:]:
            
            content = line.strip().split()

            Z = TO_Z.get(content[0])

            if Z is None:
                raise ValueError(f"Unknown element symbol in XYZ: {content[0]}")

            position = np.array([float(content[1]), float(content[2]), float(content[3])])
            
            if to_bohr:
                position *= ANGSTROM_TO_BOHR

            atoms.append(Atom(Z, position))

        if len(atoms) != number_of_atoms:
            raise RuntimeError(f"Number of atoms in the file does not match the number specified in the first line: {len(atoms)} vs {number_of_atoms}")
            
    return Molecule(atoms, charge=charge, multiplicity=multiplicity)