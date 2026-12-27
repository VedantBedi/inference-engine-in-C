CC ?= cc
CFLAGS ?= -std=c11 -Wall -Wextra

run: run.c gguf.c gguf.h tensor.h
	$(CC) $(CFLAGS) run.c gguf.c -o run

.PHONY: clean
clean:
	rm -f run
