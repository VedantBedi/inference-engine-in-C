CC ?= cc
CFLAGS ?= -std=c11 -O3 -Wall -Wextra

run: run.c gguf.c tensor.c gguf.h tensor.h
	$(CC) $(CPPFLAGS) $(CFLAGS) run.c gguf.c tensor.c $(LDFLAGS) $(LDLIBS) -lm -o run

tensor_test: tensor_test.c tensor.c tensor.h
	$(CC) $(CPPFLAGS) $(CFLAGS) tensor_test.c tensor.c $(LDFLAGS) $(LDLIBS) -lm -o tensor_test

test: tensor_test
	./tensor_test

.PHONY: clean test
clean:
	rm -f run tensor_test
