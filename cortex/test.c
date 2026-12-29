// Random networks, all three engines, complete state compared as they run.
// usage: test first last
#include "cortex.h"
#include <stdio.h>
#include <sys/wait.h>
#include <unistd.h>

static uint32_t S;
static int rnd(int lo, int hi) { S = h32(S, 1, 2); return lo + S % (hi - lo + 1); }

static int one(int seed) {
	S = seed;
	int heb = seed % 3 == 0;
	Net n = {.seed = h32(seed, 5, 5), .W = TW * rnd(1, 2), .H = TH * rnd(1, 3), .na = 3, .M = rnd(3, 40), .hz = rnd(5, 60) / 10.0, .burst = seed % 4 == 1 ? 100 : 0};
	for (int i = 0; i < 2; i++)
		n.t[i] = (Type){.inh = i, .share = 205, .thr = 64 * rnd(8, 30), .keep = rnd(180, 250), .plastic = rnd(0, 3) > 0, .a1 = rnd(-40, 40), .b1 = rnd(-40, 40), .forget = rnd(0, 3)};
	int src[3] = {0, 1, rnd(0, 1)};
	for (int i = 0; i < 3; i++) {
		int s = rnd(3, heb ? 12 : 40), area = (s + 1) * (s + 1);
		n.a[i] = (Axon){.src = src[i], .ox = i == 2 ? rnd(-300, 300) : rnd(-20, 20), .oy = i == 2 ? rnd(-150, 150) : rnd(-20, 20), .s = s,
			.fan = rnd(area / 40 + 2, area), .delay = rnd(1, 15), .hebb = heb && i < 2, .a0 = rnd(-9, 9), .b0 = rnd(-9, 9)};
		n.a[i].w = clampi(rnd(1000, 9000) / n.a[i].fan * (src[i] ? 3 : 1), 1, 200);
	}
	Ref *r = ref_new(&n);
	Eng *c = eng_new(&n, 1), *e = eng_new(&n, 0);
	int64_t spikes = 0, bad = 0;
	int ticks = 700;
	for (int t = 0; t < ticks && !bad; t++) {
		int rew = rnd(0, 24) ? 0 : rnd(-2, 2);
		ref_step(r, rew); eng_step(c, rew); eng_step(e, rew);
		spikes += ref_spikes(r);
		if (t % 20 == 19 || t == ticks - 1) {
			uint64_t h = ref_digest(r);
			bad = (h != eng_digest(c)) | (h != eng_digest(e)) << 1;
		}
		if (bad) printf("seed %d tick %d MISMATCH:%s%s\n", seed, t, bad & 1 ? " conv" : "", bad & 2 ? " stamp" : "");
	}
	if (!bad) printf("ok seed %2d  %dx%d  spikes %8lld (%.1f Hz)  changed by learning %8lld%s\n", seed, n.W, n.H, spikes,
		spikes * 1000.0 / ticks / (n.W * n.H), ref_changed(r), heb ? "  hebb" : "");
	ref_free(r); eng_free(c); eng_free(e);
	return bad != 0;
}

int main(int argc, char **argv) {
	int bad = 0;
	setvbuf(stdout, 0, _IOLBF, 0);
	for (int s = atoi(argv[1]); s <= atoi(argv[2]); s++) bad |= one(s);
	return bad;
}
