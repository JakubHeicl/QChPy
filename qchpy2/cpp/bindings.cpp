#include "integrals.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/functional.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(_integrals_cpp, m) {
    m.doc() = "AO integrals calculated in C++";

    m.def(
        "calculate_ao_integrals",
        [](const py::object& basis_set,
           const py::object& molecule,
           double eri_thresh,
           const ProgressCallback& callback) {
            BasisSet cpp_basis;

            for (const auto& cgto : basis_set.attr("cgtos")) {
                ContractedGaussian cpp_cgto{
                    cgto.attr("center").cast<Vec3>(),
                    cgto.attr("ang").cast<Ang>(),
                    {},
                    0.0
                };

                for (const auto& primitive : cgto.attr("primitives")) {
                    cpp_cgto.add_primitive(
                        primitive.attr("alpha").cast<double>(),
                        primitive.attr("coeff").cast<double>()
                    );
                }

                cpp_basis.add_cgto(cpp_cgto);
            }

            Molecule cpp_molecule;

            for (const auto& atom : molecule.attr("atoms")) {
                cpp_molecule.atoms.push_back(Atom{
                    atom.attr("atomic_number").cast<int>(),
                    atom.attr("position").cast<Vec3>()
                });
            }

            AOIntegrals result = calculate_ao_integrals(
                cpp_basis,
                cpp_molecule,
                eri_thresh,
                callback
            );

            return py::make_tuple(
                result.overlap,
                result.core,
                result.eri,
                result.nuclear_repulsion
            );
        },
        py::arg("basis_set"),
        py::arg("molecule"),
        py::arg("eri_thresh") = 1e-10,
        py::arg("callback") = py::none()
    );
}