
# GGUF header reader

This program reads the header of a GGUF model file. The model path is configured
locally in `.env` and is not committed to Git.

## Configure

Copy `.env.example` to `.env` and set `FILE_PATH` to the path of your GGUF file.
Paths are resolved from the directory where you run the program. You can also
provide `FILE_PATH` as an environment variable.

## Build and run

```sh
cc -std=gnu17 -Wall -Wextra run.c -o run
./run
```
