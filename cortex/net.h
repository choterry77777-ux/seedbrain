#pragma once
#include "cortex.h"
#include <string.h>
#include <time.h>

static inline double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

// A sheet of 80% excitatory and 20% inhibitory cells whose inputs roughly
// cancel, as in cortex: 25 to 60 excitatory inputs needed to fire, 15 ms leak.
static Net cortex(int W, int H, int K, int s) {
	int w = K > 3000 ? 20 : 50;
	Net n; memset(&n, 0, sizeof n); // padding too: popbench hashes it
	n = (Net){.seed = 7, .W = W, .H = H, .na = 3, .M = 256, .hz = 1};
	n.t[0] = (Type){.share = 205, .thr = 1280, .keep = 240};
	n.t[1] = (Type){.inh = 1, .share = 205, .thr = 1280, .keep = 240};
	n.a[0] = (Axon){.src = 0, .s = s, .fan = K * 8 / 10, .w = w, .delay = 2};
	n.a[1] = (Axon){.src = 1, .s = s, .fan = K, .w = w * 9 / 2, .delay = 1};
	n.a[2] = (Axon){.src = 0, .s = s, .fan = K * 2 / 10, .w = w, .delay = 8, .ox = 300};
	return n;
}
