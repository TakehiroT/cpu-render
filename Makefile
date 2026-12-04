CXX ?= c++
CXXFLAGS ?= -O3 -mcpu=native -Wall -Wextra -pedantic
libraster.so: raster.cpp volume.hpp skin.hpp tiled_raster.hpp fast_png.hpp
	$(CXX) $(CXXFLAGS) -std=c++17 -fPIC -shared $< -lz -o $@
test: libraster.so
	python3 -m unittest discover -s tests
.PHONY: test
