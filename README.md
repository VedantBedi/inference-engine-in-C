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
