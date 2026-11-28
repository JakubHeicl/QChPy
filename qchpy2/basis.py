import numpy as np
from dataclasses import dataclass, field
import json
from pathlib import Path

from .gaussian import ContractedGaussian
from .models import Molecule, BasisSet

BASIS_SETS_DIR = Path(__file__).parent / "basis_sets"

_BASIS_SETS_FILENAMES = {"STO-2G":       Path(BASIS_SETS_DIR, "sto-2g.txt"),
                        "STO-3G":       Path(BASIS_SETS_DIR, "sto-3g.txt"),
                        "STO-4G":       Path(BASIS_SETS_DIR, "sto-4g.txt"),
                        "STO-5G":       Path(BASIS_SETS_DIR, "sto-5g.txt"),
                        "STO-6G":       Path(BASIS_SETS_DIR, "sto-6g.txt"),
                        "3-21G":        Path(BASIS_SETS_DIR, "3-21g.txt"),
                        "6-21G":        Path(BASIS_SETS_DIR, "6-21g.txt"),
                        "6-31G":        Path(BASIS_SETS_DIR, "6-31g.txt"),
                        "6-311G":       Path(BASIS_SETS_DIR, "6-311g.txt"),
                        "6-31++G":      Path(BASIS_SETS_DIR, "6-31++g.txt"),
                        "6-31++G**":    Path(BASIS_SETS_DIR, "6-31++gss.txt"),
                        "6-311+G":      Path(BASIS_SETS_DIR, "6-311+g.txt")}

def cartesian_tuples(l) -> list[tuple[int, int, int]]:

    result = []

    for i in range(l, -1, -1):
        for j in range(l-i, -1, -1):
            result.append((i, j, l-i-j))

    return result

def build_basis_set(molecule: Molecule, basis_type: str) -> BasisSet:
    
    if basis_type not in _BASIS_SETS_FILENAMES:
        raise RuntimeError(f"I do not know this basis set type: {basis_type}")
    
    with open(_BASIS_SETS_FILENAMES[basis_type], "r", encoding="utf-8") as f:
        basis_set_file: dict = json.load(f)

    elements_file: dict = basis_set_file.get("elements", {})

    basis_set = BasisSet()

    for atom in molecule.atoms:

        Z = atom.atomic_number
        atom_position = atom.position

        edata: dict = elements_file.get(str(Z))
        if edata is None:
            raise ValueError(f"Basis JSON does not contain element Z={Z}.")
        
        for shell in edata.get("electron_shells", []):
            gaussian_type: str = shell.get("function_type", "gto")

            if gaussian_type.lower() not in ["gto_cartesian", "gto"]:
                raise RuntimeError(f"I do not know this type of gaussian: {gaussian_type}")
            
            ls = [int(l) for l in shell["angular_momentum"]]    #list[int]
            exps = [float(exp) for exp in shell["exponents"]]   #list[float]
            coeffs_all = shell["coefficients"]                  #list[list[str]]

            for l, coeffs in zip(ls, coeffs_all):
                for cartesian_tuple in cartesian_tuples(l):

                    cgto = ContractedGaussian(atom_position, cartesian_tuple)

                    for alpha, coeff in zip(exps, coeffs):

                        cgto.add_primitive(alpha, float(coeff))

                    basis_set.add_cgto(cgto)
    
    return basis_set