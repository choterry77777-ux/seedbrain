CFLAGS = -O3 -mcpu=native -std=gnu17 -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare
all: test bench popbench
test: test.c ref.c cortex.c cortex.h
	clang $(CFLAGS) -o $@ test.c ref.c cortex.c
bench: bench.c ref.c cortex.c cortex.h net.h
	clang $(CFLAGS) -o $@ bench.c ref.c cortex.c
MODES = 12
popbench: popbench.c pop.c gpu.m cortex.c cortex.h net.h pop.h gpu.h
	clang $(CFLAGS) -ffast-math -DMODES=$(MODES) -fobjc-arc -framework Metal -framework Foundation -o $@ popbench.c pop.c cortex.c gpu.m
librom.dylib: romlib.c pop.c cortex.h net.h pop.h
	clang $(CFLAGS) -ffast-math -dynamiclib -o $@ romlib.c pop.c
rom$(MODES).bin: rom.py librom.dylib
	python3 rom.py rom 1000 $(MODES)
check: test
	@for i in 0 1 2 3 4 5 6 7; do ./test $$((i*4)) $$((i*4+3)) & p="$$p $$!"; done; for q in $$p; do wait $$q || f=1; done; [ -z "$$f" ] && echo ALL SAME
