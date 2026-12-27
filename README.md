# MicroInfer

A small GGUF parser written in C.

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
