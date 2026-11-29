from collections.abc import Callable

from ..basis import BasisSet
from ..models import Molecule

def calculate_ao_integrals(
    basis_set: BasisSet, 
    molecule: Molecule, 
    eri_thresh: float = 1e-10, 
    progress_callback: Callable[[str, int, int], None] | None = None
) -> tuple[list[list[float]], list[list[float]], list[list[list[list[float]]]], float]:
    ...