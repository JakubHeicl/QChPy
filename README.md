# QChPy

QChPy is an educational quantum chemistry project for exploring Gaussian basis functions, molecular integrals, Hartree–Fock calculations, and numerical integration on molecular grids. The main interface is Python, with an optional C++ implementation of the AO integral calculation.

## Features

- Molecular geometries from XYZ files, with coordinates converted from ångström to bohr.
- Contracted Cartesian Gaussian basis functions from bundled basis-set data.
- Overlap, kinetic, nuclear attraction, and electron repulsion integrals, with Schwarz screening for electron repulsion integrals.
- Restricted Hartree–Fock (RHF) and generalized Hartree–Fock (GHF) SCF calculations.
- AO-to-MO integral transformations and an MP2 energy function.
- Molecular integration grids with radial quadrature, Lebedev angular grids, and Becke partition weights.
- RHF electron density evaluated on a grid and integrated numerically.
- An optional C++ AO-integral backend exposed through pybind11. Python code is used when the extension cannot be imported.

## Requirements

The current code has been run with Python 3.14. It requires NumPy, SciPy, Numba, and tqdm. To work in notebooks, install Jupyter's kernel and widget support as well.

From the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install numpy scipy numba tqdm
```

For notebooks:

```bash
.venv/bin/python -m pip install ipykernel ipywidgets
```

Select the project's `.venv` as the notebook kernel. The repository currently has no package installation metadata, so run Python from the repository root or add the repository root to `sys.path`.

## Hartree–Fock calculation

The following example reads the supplied water geometry and performs an RHF calculation:

```python
from qchpy import build_basis_set, calculate_ao_integrals, hf, load_molecule_from_xyz

molecule = load_molecule_from_xyz("tests/H2O.xyz")
basis_set = build_basis_set(molecule, "STO-3G")
ao_integrals = calculate_ao_integrals(basis_set, molecule)
result = hf.rhf(ao_integrals, molecule)

print("Converged:", result.converged)
print("Iterations:", result.iterations)
print("Total energy:", result.total_energy)
print("Orbital energies:", result.orbital_energies)
print("MO coefficients:\n", result.coefficients)
```

Call `hf.ghf(ao_integrals, molecule)` for a generalized Hartree–Fock calculation. `load_molecule_from_xyz` accepts `charge` and `multiplicity` arguments and converts coordinates from ångström to bohr by default. Set `to_bohr=False` when the input coordinates are already in bohr.

SCF options can be passed as the third argument:

```python
from qchpy.models import SCFOptions

options = SCFOptions(max_iterations=100, energy_tolerance=1e-8,
                     density_tolerance=1e-6, damping_factor=0.1)
result = hf.rhf(ao_integrals, molecule, options)
```

The RHF coefficient array has shape `(number of AO functions, number of MO orbitals)`. GHF coefficients have shape `(number of AO functions, 2, number of spin orbitals)`.

To display progress during AO integral construction:

```python
from qchpy import ao_integral_progress

with ao_integral_progress() as progress:
    ao_integrals = calculate_ao_integrals(
        basis_set, molecule, progress_callback=progress
    )
```

## Numerical integration

After the RHF calculation, construct the electron density from the MO coefficients and integrate it over the molecular grid:

```python
from qchpy.grid_integration import integral, rhf_density_from_C

density = rhf_density_from_C(result.coefficients, basis_set, molecule)
electron_count = integral(density, molecule, N_r=100, N_omega=110)
print("Integrated electron density:", electron_count)
```

For neutral water, the result should approach 10 electrons as the grid is refined. `N_r` is the number of radial points per atom and `N_omega` selects a Lebedev grid with 50, 110, 194, or 1454 directions. The first grid calculation may take longer while Numba compiles its functions. The `tests/` directory contains notebooks with further examples.

## Visualizing molecular orbitals

Install Matplotlib to plot molecular orbitals:

```bash
.venv/bin/python -m pip install matplotlib
```

Using the RHF result and basis from the example above, plot the first orbital on the xy plane:

```python
from qchpy.visualization import plot_orbital

fig, ax = plot_orbital(basis_set, result.coefficients, 0, plane="xy")
```

Coordinates and limits are in bohr. Choose `plane="xy"`, `"xz"` or `"yz"` and set `position` to locate the fixed coordinate. `component="density"` plots the squared magnitude of the selected orbital. For GHF coefficients, select a spin component with `spin=0` or `spin=1`. The function returns the Matplotlib figure and axes and accepts an optional `ax` argument.

For a three-dimensional view, use `plot_orbital_3d`. It displays grid voxels whose absolute value is at least `level` times the maximum, with different colors for positive and negative values. Atom positions can be shown as points:

```python
from qchpy.visualization import plot_orbital_3d

fig, ax = plot_orbital_3d(
    basis_set, result.coefficients, 0,
    molecule=molecule, limits=(-5, 5), resolution=30, level=0.2,
)
```

The 3D plot uses the same `spin` and `component` options as the plane plot. Increasing `resolution` makes the voxel surface finer and increases evaluation time.

## Basis sets

The bundled basis sets are `STO-2G`, `STO-3G`, `STO-4G`, `STO-5G`, `STO-6G`, `3-21G`, `6-21G`, `6-31G`, `6-311G`, `6-31++G`, `6-31++G**`, and `6-311+G`. Data files are in `qchpy/basis_sets/`. Availability of individual elements depends on the chosen file.

## Optional C++ backend

The Python interface tries to import `qchpy.cpp._integrals_cpp` and falls back to the Python AO-integral implementation on `ImportError`. A compiled extension is specific to the Python version and platform used to build it.

To build the extension on Linux, install a C++17 compiler, Python development headers, and Boost headers. Install pybind11 into the project's Python environment:

```bash
.venv/bin/python -m pip install pybind11
```

Then, from the repository root:

```bash
c++ -O3 -shared -std=c++17 -fPIC \
    $(.venv/bin/python -m pybind11 --includes) \
    qchpy/cpp/bindings.cpp \
    qchpy/cpp/gaussian.cpp \
    qchpy/cpp/ao_integrals.cpp \
    qchpy/cpp/models.cpp \
    -o qchpy/cpp/_integrals_cpp$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
```

Verify that the extension can be imported:

```bash
.venv/bin/python -c 'from qchpy.cpp import _integrals_cpp; print(_integrals_cpp)'
```

## Project layout

- `qchpy/geometry.py`, `models.py`, and `basis.py` contain molecular data structures, XYZ loading, and basis construction.
- `qchpy/gaussian.py` and `ao_integrals.py` implement Gaussian functions and AO integrals.
- `qchpy/cpp/` contains the C++ AO-integral implementation and Python bindings.
- `qchpy/hf/` contains the SCF cycle and RHF/GHF methods.
- `qchpy/grid_integration/` contains molecular grids, quadratures, partition weights, and density integration.
- `qchpy/transformations.py` and `mp2.py` contain orbital transformations and an MP2 energy function.
- `tests/` contains XYZ files and example notebooks.

The full four-index ERI tensor is stored in memory, so calculations become expensive as the basis grows. RHF density integration assumes doubly occupied spatial orbitals.
