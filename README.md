# QChPy

QChPy is a small educational quantum chemistry code written in Python. It reads molecular geometries from `.xyz` files, builds contracted Cartesian Gaussian basis functions, evaluates one- and two-electron integrals, runs Hartree-Fock SCF calculations, and can build simple CI Hamiltonians on top of the GHF molecular orbital basis.

The code is meant to be transparent and hackable rather than production-fast. It is useful for learning the moving parts of a minimal ab initio workflow: basis construction, AO integrals, SCF, spin-orbital transformations, determinants, FCI, and CISD.

## Features

- Standard `.xyz` input parser with Angstrom to bohr conversion.
- Contracted Cartesian Gaussian basis functions loaded from Basis Set Exchange-style JSON files.
- One-electron integrals: overlap, kinetic energy, and nuclear attraction.
- Two-electron repulsion integrals with Schwarz screening.
- Restricted Hartree-Fock (RHF) for closed-shell even-electron systems.
- Generalized Hartree-Fock (GHF) using spin-orbital matrices.
- Full configuration interaction (FCI) and CISD through a brute-force determinant Hamiltonian.
- Command-line entry point through `python -m qchpy`.

## Repository Layout

- `qchpy/__main__.py` - command-line interface.
- `qchpy/hf.py` - RHF/GHF wrappers and HF preparation helpers.
- `qchpy/scf.py` - SCF matrix construction, solvers, density matrices, and energies.
- `qchpy/integrals.py` - AO integral builders and nuclear repulsion energy.
- `qchpy/gaussian_calc.py` - primitive and contracted Gaussian objects plus integral recursions.
- `qchpy/basis_set.py` - basis-set loading and contracted basis construction.
- `qchpy/ci.py` - FCI/CISD wrappers.
- `qchpy/ci_builder.py` - determinant utilities, AO to MO transformations, and CI Hamiltonian construction.
- `qchpy/utils.py` - geometry parsing, element tables, Boys function, and small math helpers.
- `qchpy/basis_sets/` - bundled basis-set data files.
- `examples/` - sample geometries and reference outputs from earlier runs.

## Requirements

- Python 3.10+
- `numpy`
- `scipy`
- `tqdm`

Install the Python dependencies manually from the repository root:

```bash
python -m pip install numpy scipy tqdm
```

There is currently no package metadata file, so the simplest way to run the project is from the repository root with `python -m qchpy`.

## Input Format

QChPy expects a standard `.xyz` geometry file:

- line 1: number of atoms
- line 2: comment line
- remaining lines: `ElementSymbol x y z`

Coordinates are expected in Angstrom and are converted internally to bohr.

Example:

```text
3
water
O  0.10297483  0.41189931  0.00000000
H  1.06297483  0.41189931  0.00000000
H -0.21747975  1.31683514  0.00000000
```

## Supported Basis Sets

The bundled basis sets are:

- `STO-2G`
- `STO-3G`
- `STO-4G`
- `STO-5G`
- `STO-6G`
- `3-21G`
- `6-21G`
- `6-31G`
- `6-311G`
- `6-31++G`
- `6-31++G**`
- `6-311+G`

You can print the list recognized by the current code with:

```bash
python -m qchpy --showb
```

The files in `qchpy/basis_sets/` use a JSON structure similar to data from https://www.basissetexchange.org/. The current parser expects Gaussian/cartesian shells and may need extension for more exotic shell types.

## Command-Line Usage

Run a GHF calculation:

```bash
python -m qchpy --input examples/H.xyz --basis STO-2G --ghf
```

Run RHF for an even-electron closed-shell example:

```bash
python -m qchpy --input examples/H2O.xyz --basis STO-2G --rhf
```

Run FCI. The CLI first performs a GHF calculation, transforms the integrals to the spin-orbital MO basis, and diagonalizes the FCI Hamiltonian:

```bash
python -m qchpy --input examples/H.xyz --basis STO-2G --fci
```

Run CISD:

```bash
python -m qchpy --input examples/H2O.xyz --basis STO-2G --cisd --maxit 50
```

Use custom SCF settings:

```bash
python -m qchpy --input examples/H2O.xyz --basis STO-2G --ghf --etol 1e-8 --ptol 1e-6 --maxit 50 --damping 0.1
```

The CLI can run more than one selected method in one command if multiple method flags are supplied. If no method flag is supplied, no calculation is executed.

### Command-Line Arguments

- `--input` - input geometry file in `.xyz` format.
- `--basis` - basis-set name; the CLI normalizes it to uppercase.
- `--showb` - print available basis sets and exit.
- `--nelec` - total number of electrons; if omitted, QChPy uses `sum(Z)` for a neutral molecule.
- `--etol` - SCF energy convergence threshold.
- `--ptol` - SCF density RMS convergence threshold.
- `--maxit` - maximum number of SCF iterations.
- `--damping` - density damping factor used in SCF updates.
- `--rhf` - run restricted Hartree-Fock.
- `--ghf` - run generalized Hartree-Fock.
- `--fci` - run GHF followed by full configuration interaction.
- `--cisd` - run GHF followed by CISD.
- `--output` - parsed for compatibility, but the current CLI prints summaries to stdout and does not write a detailed report.

## Python API

RHF/GHF calculations can be assembled directly from Python:

```python
from qchpy.hf import prepare_hf, rhf, ghf
from qchpy.integrals import build_ao_integrals

basis, mol = prepare_hf("examples/H2O.xyz", "STO-2G")
ao_integrals = build_ao_integrals(basis.cgtos, mol.atoms)

rhf_result = rhf(basis.cgtos, mol, ao_integrals)
ghf_result = ghf(basis.cgtos, mol, ao_integrals)

print(rhf_result.E_tot)
print(ghf_result.E_tot)
```

CI calculations use the GHF molecular orbitals:

```python
from qchpy.ci import prepare_ci, fci, cisd
from qchpy.hf import prepare_hf, ghf
from qchpy.integrals import build_ao_integrals

basis, mol = prepare_hf("examples/H.xyz", "STO-2G")
ao_integrals = build_ao_integrals(basis.cgtos, mol.atoms)

ghf_result = ghf(basis.cgtos, mol, ao_integrals)
h_mol, g_mol = prepare_ci(ghf_result, ao_integrals)

fci_result = fci(h_mol, g_mol, mol.n_elec, ao_integrals.enuc)
cisd_result = cisd(h_mol, g_mol, mol.n_elec, ao_integrals.enuc)

print(fci_result.Es[0])
print(cisd_result.Es[0])
```

## Output And Artifacts

The current CLI prints a concise summary with total energy, electronic energy, iteration count, and convergence status where applicable.

During AO integral construction, `build_eri()` saves the full electron repulsion tensor to `eri.npy` in the current working directory. This is an implementation artifact and can become large because the full ERI tensor is stored explicitly.

The `.out` files under `examples/` are reference outputs from earlier versions/runs of the project. They are useful for comparison, but the current CLI does not generate those detailed reports.

## Limitations

- RHF is limited to even-electron closed-shell calculations.
- No geometry optimization, gradients, frequencies, or excited-state workflow beyond simple CI diagonalization.
- No UHF/ROHF implementation.
- SCF convergence uses damping but not DIIS.
- ERIs are stored as a full four-index tensor, so memory use grows quickly with basis size.
- FCI/CISD determinant generation and Hamiltonian construction are brute-force and scale combinatorially.
- Basis-set support depends on the bundled JSON parser and currently targets Cartesian Gaussian shells.

## Example Files

The repository includes small input examples:

- `examples/H.xyz`
- `examples/Li.xyz`
- `examples/H2O.xyz`
- `examples/NH3.xyz`
- `examples/guanine.xyz`

For quick checks, prefer the smallest systems and minimal basis sets first. Larger molecules or larger basis sets can spend most of their time in ERI construction and CI Hamiltonian building.
