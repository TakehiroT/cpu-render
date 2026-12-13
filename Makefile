CXX ?= c++
CXXFLAGS ?= -O3 -mcpu=native -Wall -Wextra -pedantic
libraster.so: raster.cpp volume.hpp volume_v3.hpp skin.hpp cloth_xpbd.hpp meshopt_decode.hpp tiled_raster.hpp v4.hpp v4_types.hpp v4_post.hpp mtoon.hpp face_look.hpp tangent.hpp fast_png.hpp audit_video.hpp parallel.hpp post.hpp dof.hpp grading.hpp srgb_encode.hpp blue_noise.hpp lighting.hpp pbr.hpp reflection.hpp spring_bone.hpp build/mikktspace.o Makefile
	$(CXX) $(CXXFLAGS) -ffp-contract=on -std=c++17 -fPIC -shared $< build/mikktspace.o -lz -o $@

build/mikktspace.o: third_party/mikktspace/mikktspace.c third_party/mikktspace/mikktspace.h Makefile
	mkdir -p build
	$(CC) $(CPPFLAGS) $(CFLAGS) -O3 -std=c99 -fPIC -c $< -o $@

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
