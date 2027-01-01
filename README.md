# MicroInfer

A small GGUF parser and CPU tensor engine written in C.

## Build and run

```sh
make run
./run /path/to/model.gguf
./run /path/to/model.gguf output_norm.weight
```

The optional second argument selects a tensor to load by name. Without it, the program loads the first tensor in the file. Running without arguments uses the local model path in `run.c`.

`tensor.h` defines GGUF-compatible tensor types and dimension limits. `gguf.h` defines the parser API and tensor descriptors. `gguf.c` parses and validates the file, loads raw tensor weights, and frees allocated resources. `run.c` demonstrates how to use the API.

## Weight access

`gguf_open()` attempts to memory-map the validated file. `gguf_tensor_data()` returns read-only weight bytes that belong to the context until `gguf_close()`. When mapping is unavailable, each requested tensor is read into a buffer owned by the context. `gguf_load_tensor()` still returns an independently allocated copy when needed.

The default build uses portable `-O3` optimization. To test the buffered backend, use `make clean` followed by `make run CPPFLAGS=-DMICROINFER_NO_MMAP`.

## Tensor operations

`tensor_create()` allocates writable contiguous F32 tensors. `tensor_view()` and
`tensor_view_typed()` borrow storage, including GGUF weights, and must be released
before the underlying storage is destroyed. Dimension zero is the fastest-changing
axis. For encoded weights, stride zero is the storage block size in bytes.

- `tensor_add`, `tensor_mul`, `tensor_dot`: elementwise operations and vector reduction.
- `tensor_matvec`, `tensor_matmul`: A has dimensions `{K, M}`, B `{N, K}`, and
  matrix output `{N, M}`. Matrix-vector inputs and outputs have `{K}` and `{M}`.
  The first operand may be encoded GGUF weights; the second is F32.
- `tensor_reshape` creates a borrowed F32 view with the same element count;
  `tensor_transpose` writes a 2D F32 transpose to independently allocated storage.
- `tensor_rmsnorm`, `tensor_silu`, `tensor_softmax`: F32 activation operations.
  RMSNorm and softmax operate along dimension zero, independently for every row.
  RMSNorm optionally multiplies by an F32 weight vector. Softmax supports masked
  entries (`-INFINITY`), rejects fully masked rows and NaNs, and splits mass across
  positive infinities. Unary operations support exact in-place output.
- `tensor_dequantize`: convert F32/F16/BF16/F64 or Q4_0/Q8_0/Q4_K/Q6_K into F32.
  Dot and matrix operations decode quantized blocks as needed, without allocating
  a complete decoded weight matrix.

Matrix multiplication packs panels of B for contiguous dot products; transpose
uses cache tiles. Dot products use NEON on ARM or SSE2 on x86 when available,
with a portable scalar fallback. SIMD changes floating-point addition order.
Use `CPPFLAGS=-DMICROINFER_NO_SIMD` for the scalar path (rebuild with `make clean`).
Run `make test` for numerical checks of the dense and quantized kernels.
