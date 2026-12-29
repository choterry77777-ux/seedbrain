// Lets rom.py run the group engine.
#include "net.h"
#include "pop.h"
Pop *bench_pop(int side, int K, int s, int g, double hz, int burst, int lit, int seed) {
	Net n = cortex(side, side, K, s);
	n.hz = hz; n.burst = burst; n.lit = lit; n.seed = seed;
	return pop_new(&n, g);
}
