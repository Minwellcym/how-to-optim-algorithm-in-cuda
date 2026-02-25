# AGENTS.md

## Cursor Cloud specific instructions

### Overview

This is **how-to-optim-algorithm-in-cuda** — a collection of standalone CUDA kernel optimization tutorials and benchmarks. There is no unified application, no web service, no database, and no package manager (no `package.json`, `requirements.txt`, or `CMakeLists.txt`). Each subdirectory contains independent CUDA examples compiled via its own `Makefile` or directly with `nvcc`.

### Build environment

- **CUDA Toolkit 12.6** is installed at `/usr/local/cuda-12.6`. Ensure `PATH` includes `/usr/local/cuda/bin`.
- Most Makefiles reference `/usr/local/cuda/bin/nvcc` directly, so the default symlink works.
- Most kernels target **`sm_80`** (Ampere / A100). The `cutlass/cfx-article-src/pipeline-gemm` targets `sm_90a` (Hopper).
- `libcublas-dev-12-6` is installed for examples that need cuBLAS headers (e.g., `gemv/`).

### Building CUDA examples

Each subdirectory with a `Makefile` can be built independently:

```bash
cd reduce && mkdir -p bin && make
cd elementwise && mkdir -p bin && make
cd UpsampleNearest2D && mkdir -p bin && make
cd gemv && nvcc -arch=sm_80 -o sgemv_v0 sgemv_v0.cu -lcublas
```

**Note:** Running compiled binaries requires an NVIDIA GPU. The cloud VM does not have a GPU, so compilation is verified but execution is not possible.

### Known build issues in the repo

- `FastAtomicAdd/fast_atomic_add_half.cu` uses `std::uintptr_t` without including `<cstdint>` — pre-existing source issue, 2 of 3 files compile fine.
- `softmax/oneflow_softmax.cu` and `oneflow-cuda-optimize-skills/fused_softmax/` have hardcoded include paths to a developer's local CUB/Thrust directory.
- `linear-attention/causal_product_cuda.cu` requires PyTorch C++ headers (torch/extension.h).

### Python files

Python scripts are scattered across directories (triton/, pytorch-blogs-codes/float8/, meagtron-lm/, etc.). Most require `torch` with CUDA, `triton`, `flash-attn`, or `transformers` and cannot run without a GPU. Linting can be done with:

```bash
pyflakes <file.py>
python3 -m py_compile <file.py>
```

### Linting

There is no project-wide linting configuration. Use `pyflakes` for Python files and compiler warnings for CUDA files.

### Testing

There is one test file (`tests/test_flash_attenton.py`) that requires `flash-attn` and a GPU to run.
