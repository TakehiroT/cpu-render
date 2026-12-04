CXX ?= c++
CXXFLAGS ?= -O3 -mcpu=native -Wall -Wextra -pedantic
libraster.so: raster.cpp volume.hpp skin.hpp tiled_raster.hpp fast_png.hpp parallel.hpp post.hpp grading.hpp srgb_encode.hpp Makefile
	$(CXX) $(CXXFLAGS) -std=c++17 -fPIC -shared $< -lz -o $@
PREFIX ?= $(HOME)/.local
BINDIR ?= $(PREFIX)/bin

test: libraster.so
	python3 -m unittest discover -s tests

install: libraster.so
	mkdir -p "$(BINDIR)"
	chmod +x cli.py
	ln -sf "$(CURDIR)/cli.py" "$(BINDIR)/cpu-render"

uninstall:
	rm -f "$(BINDIR)/cpu-render"

.PHONY: test install uninstall
