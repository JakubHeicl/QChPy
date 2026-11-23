cmake_minimum_required(VERSION 3.18)

project(integrals_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

# If pybind11 was installed with pip into the active Python environment,
# ask that interpreter where pybind11's CMake config lives.
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    RESULT_VARIABLE PYBIND11_CMAKEDIR_RESULT
    OUTPUT_VARIABLE PYBIND11_CMAKEDIR
    ERROR_QUIET
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

if(PYBIND11_CMAKEDIR_RESULT EQUAL 0 AND PYBIND11_CMAKEDIR)
    list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKEDIR}")
endif()

find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(integrals_cpp integrals.cpp)

target_compile_features(integrals_cpp PRIVATE cxx_std_17)

if(MSVC)
    target_compile_options(integrals_cpp PRIVATE /EHsc /bigobj)
endif()
