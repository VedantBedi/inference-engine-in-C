CC ?= cc
CFLAGS ?= -std=c11 -O3 -Wall -Wextra

run: run.c gguf.c gguf.h tensor.h
	$(CC) $(CPPFLAGS) $(CFLAGS) run.c gguf.c $(LDFLAGS) $(LDLIBS) -o run

.PHONY: clean
clean:
	rm -f run
