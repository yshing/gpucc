UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)

CXX := clang++
CC := clang
OBJCXX_FLAGS := -O2 -std=c++17 -fobjc-arc -DGPUCC_METAL -DGPUCC_HAS_ARCH_D -Isrc
METAL_LIBS := -framework Metal -framework Foundation

METAL_HEADERS := src/metal/metal_compat.metal.h src/metal/common_types.metal.h \
                 src/metal/gpu_x86_enc.metal.h src/metal/gpu_types.metal.h \
                 src/metal/gpu_decl_pass.metal.h src/metal/gpu_decl_kernels.metal.h \
                 src/metal/gpu_func_codegen.metal.h \
                 src/metal/gpu_ir.metal.h src/metal/gpu_parse_lean.metal.h \
                 src/metal/gpu_par_split.metal.h \
                 src/metal/gpu_elf.metal.h \
                 src/metal/gpu_arm64_enc.metal.h src/metal/gpu_arm64_lower.metal.h \
                 src/metal/gpu_macho.metal.h

SHADERS := build/shaders/metal_primitives.metal \
           build/shaders/gpu_preprocess.metal \
           build/shaders/gpu_lexer.metal \
           build/shaders/gpu_struct_index.metal \
           build/shaders/arch_abc.metal \
           build/shaders/arch_d.metal \
           build/shaders/arch_d_arm64.metal

MTL_OBJS := build/metal_runtime.o \
            build/metal_primitives.o \
            build/frontend_metal.o \
            build/arch_abc_metal.o \
            build/arch_d_metal.o \
            build/main_metal.o

SQLITE_DIR := benchmarks/sqlite-amalgamation-3470200
SQLITE_FLAGS := -I$(SQLITE_DIR) -DSQLITE_THREADSAFE=0 -DSQLITE_OMIT_LOAD_EXTENSION

all: build/metal_compile_check $(SHADERS) build/gpucc build/gpucc-client

build:
	mkdir -p build build/shaders

build/metal_compile_check: src/metal_compile_check.mm | build
	$(CXX) -O2 -std=c++17 -fobjc-arc $< $(METAL_LIBS) -o $@

build/shaders/metal_primitives.metal: src/metal/metal_primitives.metal src/metal/metal_compat.metal.h src/metal/common_types.metal.h build/metal_compile_check | build
	python3 scripts/bundle_metal.py $< -o $@
	python3 scripts/check_no_recursion.py $@
	./build/metal_compile_check $@

build/shaders/gpu_preprocess.metal: src/metal/gpu_preprocess.metal src/metal/metal_compat.metal.h src/metal/common_types.metal.h build/metal_compile_check | build
	python3 scripts/bundle_metal.py $< -o $@
	python3 scripts/check_no_recursion.py $@
	./build/metal_compile_check $@

build/shaders/gpu_lexer.metal: src/metal/gpu_lexer.metal src/metal/metal_compat.metal.h src/metal/common_types.metal.h build/metal_compile_check | build
	python3 scripts/bundle_metal.py $< -o $@
	python3 scripts/check_no_recursion.py $@
	./build/metal_compile_check $@

build/shaders/gpu_struct_index.metal: src/metal/gpu_struct_index.metal src/metal/metal_compat.metal.h src/metal/common_types.metal.h build/metal_compile_check | build
	python3 scripts/bundle_metal.py $< -o $@
	python3 scripts/check_no_recursion.py $@
	./build/metal_compile_check $@

build/shaders/arch_abc.metal: src/metal/arch_abc.metal $(METAL_HEADERS) build/metal_compile_check | build
	python3 scripts/bundle_metal.py $< -o $@
	python3 scripts/check_no_recursion.py $@
	./build/metal_compile_check $@

build/shaders/arch_d.metal: src/metal/arch_d.metal $(METAL_HEADERS) build/metal_compile_check | build
	python3 scripts/bundle_metal.py $< -o $@
	python3 scripts/check_no_recursion.py $@
	./build/metal_compile_check $@

build/shaders/arch_d_arm64.metal: src/metal/arch_d_arm64.metal $(METAL_HEADERS) build/metal_compile_check | build
	python3 scripts/bundle_metal.py $< -o $@
	python3 scripts/check_no_recursion.py $@
	./build/metal_compile_check $@

build/gpucc-client: src/gpucc_client.c | build
	$(CC) -O2 -Wall -Wextra $< -o $@

build/metal_runtime.o: src/metal_runtime.mm src/metal_runtime.h | build
	$(CXX) $(OBJCXX_FLAGS) -c $< -o $@

build/metal_primitives.o: src/metal_primitives.mm src/metal_primitives.h src/metal_runtime.h | build
	$(CXX) $(OBJCXX_FLAGS) -c $< -o $@

build/frontend_metal.o: src/frontend_metal.mm src/common.cuh src/compiler_api.hpp src/metal_runtime.h src/metal_primitives.h | build
	$(CXX) $(OBJCXX_FLAGS) -c $< -o $@

build/arch_abc_metal.o: src/arch_abc_metal.mm src/common.cuh src/compiler_api.hpp src/metal_runtime.h src/metal_primitives.h | build
	$(CXX) $(OBJCXX_FLAGS) -c $< -o $@

build/arch_d_metal.o: src/arch_d_metal.mm src/common.cuh src/compiler_api.hpp src/metal_runtime.h src/metal_primitives.h src/host_asm_emit.hpp src/host_mini_x86_asm.hpp src/host_elf_merge.hpp src/metal_ir_host_defs.hpp | build
	$(CXX) $(OBJCXX_FLAGS) -c $< -o $@

build/main_metal.o: src/main_metal.mm src/common.cuh src/compiler_api.hpp src/host_vfs.hpp src/metal_runtime.h | build
	$(CXX) $(OBJCXX_FLAGS) -c $< -o $@

build/gpucc: $(MTL_OBJS)
	$(CXX) -O2 -std=c++17 -fobjc-arc $(MTL_OBJS) $(METAL_LIBS) -o $@

test: all
	@echo "==> Running C99 torture suite (Metal Arch D)..."
	GPUCC_SYSROOT="$(CURDIR)/build/linux-sysroot" GPUCC_LINKER="$(CURDIR)/scripts/docker_x86_64_cc.sh" \
		./build/gpucc --arch=D --profile tests/c99_torture.c -lm -o build/test_c99_torture_d && \
		./scripts/docker_x86_64_run.sh timeout 30 ./build/test_c99_torture_d
	@echo "==> Running C99 torture suite (Metal Arch C)..."
	GPUCC_SYSROOT="$(CURDIR)/build/linux-sysroot" GPUCC_LINKER="$(CURDIR)/scripts/docker_x86_64_cc.sh" \
		./build/gpucc --arch=C --profile tests/c99_torture.c -lm -o build/test_c99_torture_c && \
		./scripts/docker_x86_64_run.sh timeout 30 ./build/test_c99_torture_c
	@echo "==> Running kernel features test suite (Metal Arch D)..."
	GPUCC_SYSROOT="$(CURDIR)/build/linux-sysroot" GPUCC_LINKER="$(CURDIR)/scripts/docker_x86_64_cc.sh" \
		./build/gpucc --arch=D --profile -D__GNUC__=13 -funsigned-char tests/kernel_features_test.c -o build/test_kernel_features_d && \
		./scripts/docker_x86_64_run.sh timeout 30 ./build/test_kernel_features_d
	@echo "==> Running kernel features test suite (Metal Arch C)..."
	GPUCC_SYSROOT="$(CURDIR)/build/linux-sysroot" GPUCC_LINKER="$(CURDIR)/scripts/docker_x86_64_cc.sh" \
		./build/gpucc --arch=C --profile -D__GNUC__=13 -funsigned-char tests/kernel_features_test.c -o build/test_kernel_features_c && \
		./scripts/docker_x86_64_run.sh timeout 30 ./build/test_kernel_features_c
	@echo "==> Running inline-asm torture suite (Metal Arch D)..."
	GPUCC_SYSROOT="$(CURDIR)/build/linux-sysroot" GPUCC_LINKER="$(CURDIR)/scripts/docker_x86_64_cc.sh" \
		./build/gpucc --arch=D --profile tests/asm_torture.c -lm -o build/test_asm_torture_d && \
		./scripts/docker_x86_64_run.sh timeout 30 ./build/test_asm_torture_d
	@echo "==> Metal test suites passed!"

test-sqlite: all
	@if [ ! -f build/sqlite3_ref_gcc ]; then \
		echo "==> Building SQLite 3.47 gcc -O2 reference..."; \
		./scripts/docker_x86_64_cc.sh -O2 $(SQLITE_FLAGS) $(SQLITE_DIR)/sqlite3.c $(SQLITE_DIR)/shell.c -lm -o build/sqlite3_ref_gcc; \
	fi
	@echo "==> Compiling SQLite 3.47 with gpucc (Metal Arch D)..."
	GPUCC_SYSROOT="$(CURDIR)/build/linux-sysroot" GPUCC_LINKER="$(CURDIR)/scripts/docker_x86_64_cc.sh" \
		./build/gpucc --arch=D --profile $(SQLITE_FLAGS) $(SQLITE_DIR)/sqlite3.c $(SQLITE_DIR)/shell.c -lm -o build/sqlite3_gpucc_d
	@echo "==> Verifying bit-identical output vs gcc -O2..."
	./scripts/docker_x86_64_run.sh timeout 60 ./build/sqlite3_ref_gcc < scripts/sqlite_verify.sql > build/sqlite_ref_out.txt
	./scripts/docker_x86_64_run.sh timeout 60 ./build/sqlite3_gpucc_d < scripts/sqlite_verify.sql > build/sqlite_gpucc_d_out.txt
	diff -u build/sqlite_ref_out.txt build/sqlite_gpucc_d_out.txt
	shasum -a 256 build/sqlite_ref_out.txt build/sqlite_gpucc_d_out.txt
	@rm -f build/sqlite_ref_out.txt build/sqlite_gpucc_d_out.txt
	@echo "==> SQLite 3.47 BIT-IDENTICAL VERIFICATION PASSED!"

test-native: all
	@echo "==> Running C99 torture suite (NATIVE Apple Silicon ARM64 Mach-O)..."
	./build/gpucc --target=arm64-darwin --profile tests/c99_torture.c -o build/test_c99_arm64 && \
		file build/test_c99_arm64 && \
		./build/test_c99_arm64
	@echo "==> Running kernel features test suite (NATIVE Apple Silicon ARM64 Mach-O)..."
	./build/gpucc --target=arm64-darwin --profile -D__GNUC__=13 -funsigned-char tests/kernel_features_test.c -o build/test_kernel_features_arm64 && \
		./build/test_kernel_features_arm64
	@echo "==> Native ARM64 test suites passed!"

test-sqlite-native: all
	@if [ ! -f build/sqlite3_ref_clang ]; then \
		echo "==> Building SQLite 3.47 native clang -O2 reference..."; \
		clang -O2 $(SQLITE_FLAGS) $(SQLITE_DIR)/sqlite3.c $(SQLITE_DIR)/shell.c -o build/sqlite3_ref_clang; \
	fi
	@echo "==> Compiling SQLite 3.47 with gpucc (NATIVE ARM64 Mach-O, ZERO Docker!)..."
	./build/gpucc --target=arm64-darwin --profile $(SQLITE_FLAGS) $(SQLITE_DIR)/sqlite3.c $(SQLITE_DIR)/shell.c -o build/sqlite3_gpucc_arm64
	@echo "==> Verifying bit-identical output vs native clang -O2..."
	./build/sqlite3_ref_clang < scripts/sqlite_verify.sql > build/sqlite_ref_clang_out.txt
	./build/sqlite3_gpucc_arm64 < scripts/sqlite_verify.sql > build/sqlite_gpucc_arm64_out.txt
	diff -u build/sqlite_ref_clang_out.txt build/sqlite_gpucc_arm64_out.txt
	shasum -a 256 build/sqlite_ref_clang_out.txt build/sqlite_gpucc_arm64_out.txt
	@rm -f build/sqlite_ref_clang_out.txt build/sqlite_gpucc_arm64_out.txt
	@echo "==> NATIVE ARM64 SQLite 3.47 BIT-IDENTICAL VERIFICATION PASSED!"

clean:
	rm -f build/*.o build/gpucc build/gpucc-client build/metal_compile_check build/test_* build/shaders/*.metal build/sqlite3_gpucc*

.PHONY: all test test-sqlite test-native test-sqlite-native clean

else

CC := gcc
NVCC := nvcc
GPU_ARCH ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '.' | sed 's/^/sm_/' | grep -E '^sm_[0-9]+$$' || echo sm_75)
NVCC_FLAGS := -O2 --ptxas-options=-O1 -arch=$(GPU_ARCH) -std=c++17

OBJS := build/frontend.o build/arch_abc.o build/arch_d.o build/main.o

all: build/gpucc build/gpucc-client

build:
	mkdir -p build

build/gpucc-client: src/gpucc_client.c | build
	$(CC) -O2 -Wall -Wextra $< -o $@

build/frontend.o: src/frontend.cu src/common.cuh src/compiler_api.hpp src/gpu_preprocess.cuh src/gpu_lexer.cuh src/gpu_struct_index.cuh | build
	$(NVCC) -O3 --ptxas-options=-O3 -arch=$(GPU_ARCH) -std=c++17 -c $< -o $@

build/arch_abc.o: src/arch_abc.cu src/common.cuh src/compiler_api.hpp src/gpu_x86_enc.cuh src/gpu_types.cuh src/gpu_decl_pass.cuh src/gpu_func_codegen.cuh src/gpu_elf.cuh | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

build/arch_d.o: src/arch_d.cu src/common.cuh src/compiler_api.hpp src/gpu_x86_enc.cuh src/gpu_types.cuh src/gpu_decl_pass.cuh src/gpu_func_codegen.cuh src/gpu_ir.cuh src/gpu_parse_lean.cuh src/gpu_elf.cuh src/host_asm_emit.hpp src/host_mini_x86_asm.hpp src/host_elf_merge.hpp | build
	$(NVCC) -O3 -Xcompiler -O3,-mavx2 --ptxas-options=-O2 -arch=$(GPU_ARCH) -std=c++17 -c $< -o $@

build/main.o: src/main.cu src/common.cuh src/compiler_api.hpp src/host_vfs.hpp | build
	$(NVCC) -O3 -Xcompiler -O3,-mavx2 --ptxas-options=-O1 -arch=$(GPU_ARCH) -std=c++17 -c $< -o $@

build/gpucc: $(OBJS)
	$(NVCC) $(NVCC_FLAGS) $(OBJS) -o $@

test: all
	@echo "==> Running C99 torture suite (Arch D)..."
	./build/gpucc tests/c99_torture.c -lm -o build/test_c99_torture && ./build/test_c99_torture
	@echo "==> Running kernel features test suite..."
	./build/gpucc -D__GNUC__=13 -funsigned-char tests/kernel_features_test.c -o build/test_kernel_features && ./build/test_kernel_features
	@echo "==> Running inline asm torture suite..."
	./build/gpucc tests/asm_torture.c -o build/test_asm_torture && ./build/test_asm_torture
	@echo "==> All test suites passed!"

clean:
	rm -f build/*.o build/gpucc build/gpucc-client build/test_*

.PHONY: all test clean

endif
