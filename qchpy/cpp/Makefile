PYTHON := $(abspath ../../.venv/bin/python)
CXX := g++

EXT_SUFFIX := $(shell $(PYTHON) -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
PYBIND_INCLUDES := $(shell $(PYTHON) -m pybind11 --includes)

CXXFLAGS := -O3 -std=c++17 -fPIC $(PYBIND_INCLUDES)

SOURCES := bindings.cpp gaussian.cpp ao_integrals.cpp models.cpp
OBJECTS := $(SOURCES:.cpp=.o)
TARGET := _integrals_cpp$(EXT_SUFFIX)

$(TARGET): $(OBJECTS)
	$(CXX) -shared $(OBJECTS) -o $(TARGET)

%.o: %.cpp integrals.hpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

.PHONY: clean

clean:
	rm -f $(OBJECTS) $(TARGET)