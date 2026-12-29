// How far do groups stray from the same sheet simulated neuron by neuron?
// The neuron engine is run with three different wirings: the spread between
// those runs is the smallest error that means anything.
#include "net.h"
#include "gpu.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

enum { SEEDS = 3, BIN = 10 };

static const Rom *rom; // set by ROM=file
static int gpu;        // set by GPU=1
static Pop *groups_new(const Net *n, int g) {
	Pop *p = pop_new(n, g);
	if (rom) pop_use(p, rom);
	return p;
}
static void load(const char *path) {
	FILE *f = fopen(path, "rb");
	if (!f) { perror(path); exit(1); }
	fseek(f, 0, SEEK_END);
	long k = ftell(f);
	int *b = malloc(k);
	rewind(f);
	if (fread(b, 1, k, f) != (size_t)k || b[0] != MODES) { fprintf(stderr, "%s has %d modes, this program wants %d\n", path, b[0], MODES); exit(1); }
	fclose(f);
	rom = (const Rom *)b;
}
typedef struct { int g, W; double *cnt; } Acc;
static void acc(void *u, int x, int y) { Acc *a = u; a->cnt[y / a->g * a->W + x / a->g]++; }

typedef struct { double rate, swing; double *psth, *map; } Res; // map: rate per group; psth: rate by phase

static Res measure(const Net *n, int g, int groups, int warm, int ticks, int period) {
	int W = n->W / g, H = n->H / g, G = W * H;
	Res r = {.psth = calloc(period, 8), .map = calloc(G, 8)};
	char path[600] = "";
	if (!groups && getenv("KEEP")) {
		uint64_t key = dig(ticks * 1000003ull + period, g * 7919ull + warm);
		for (size_t i = 0; i < sizeof *n / 4; i++) key = dig(key, ((const uint32_t *)n)[i]);
		snprintf(path, sizeof path, "%s/%016llx", getenv("KEEP"), key);
		FILE *f = fopen(path, "rb");
		if (f) {
			size_t ok = fread(&r.rate, 8, 1, f) + fread(&r.swing, 8, 1, f) + fread(r.psth, 8, period, f) + fread(r.map, 8, G, f);
			fclose(f);
			if (ok == (size_t)(2 + period + G)) return r;
		}
	}
	double *cnt = calloc(G, 8), *sum = calloc(G, 8), *sq = calloc(G, 8), N = (double)n->W * n->H;
	Eng *e = groups ? 0 : eng_new(n, 0);
	Pop *p = groups && !gpu ? groups_new(n, g) : 0;
	Gpu *u = groups && gpu ? gpu_new(n, g, rom) : 0;
	Acc a = {g, W, cnt};
	for (int t = 1; t <= warm + ticks; t++) {
		double s;
		if (u) { gpu_step(u, 1); s = gpu_spikes(u); } else if (groups) { pop_step(p); s = pop_spikes(p); } else { eng_step(e, 0); s = eng_stats(e).spikes; }
		if (t <= warm) continue;
		r.rate += s;
		r.psth[t % period] += s * 1000 / N / (ticks / period);
		if (groups) for (int i = 0; i < G; i++) cnt[i] += u ? gpu_at(u, i % W, i / W) : pop_at(p, i % W, i / W); else eng_spiked(e, acc, &a);
		if ((t - warm) % BIN == 0) for (int i = 0; i < G; i++) { sum[i] += cnt[i]; sq[i] += cnt[i] * cnt[i]; cnt[i] = 0; }
	}
	int nb = ticks / BIN; double v = 0, m = 0;
	for (int i = 0; i < G; i++) {
		double mu = sum[i] / nb;
		r.map[i] = sum[i] * 1000 / ticks / (g * g);
		v += sq[i] / nb - mu * mu; m += mu;
	}
	r.swing = v / m;
	r.rate *= 1000 / N / ticks;
	if (*path) {
		FILE *f = fopen(path, "wb");
		if (f) { fwrite(&r.rate, 8, 1, f); fwrite(&r.swing, 8, 1, f); fwrite(r.psth, 8, period, f); fwrite(r.map, 8, G, f); fclose(f); }
	}
	free(cnt); free(sum); free(sq);
	if (e) eng_free(e); else if (u) gpu_free(u); else pop_free(p);
	return r;
}

static double rms(const double *a, const double *b, int n) {
	double d = 0, m = 0;
	for (int i = 0; i < n; i++) { d += (a[i] - b[i]) * (a[i] - b[i]); m += b[i]; }
	return sqrt(d / n) / (m / n) * 100;
}

static void compare(const char *name, Net n, int g, int ticks, int period) {
	Res e[SEEDS], p[SEEDS];
	int G = n.W / g * (n.H / g);
	double *me = calloc(G, 8), *mp = calloc(G, 8), *te = calloc(period, 8), *tp = calloc(period, 8);
	double re = 0, rp = 0, se = 0, sp = 0, lo = 1e9, hi = 0;
	for (int k = 0; k < SEEDS; k++) {
		n.seed = 7 + 1000 * k;
		e[k] = measure(&n, g, 0, 400, ticks, period);
		p[k] = measure(&n, g, 1, 400, ticks, period);
		re += e[k].rate / SEEDS; rp += p[k].rate / SEEDS; se += e[k].swing / SEEDS; sp += p[k].swing / SEEDS;
		lo = fmin(lo, e[k].rate); hi = fmax(hi, e[k].rate);
		for (int i = 0; i < G; i++) { me[i] += e[k].map[i] / SEEDS; mp[i] += p[k].map[i] / SEEDS; }
		for (int i = 0; i < period; i++) { te[i] += e[k].psth[i] / SEEDS; tp[i] += p[k].psth[i] / SEEDS; }
	}
	printf("%-22s g=%3d | rate: neurons %6.3f Hz (%.3f-%.3f)  groups %6.3f  error %+5.1f%% | swing %5.2f vs %5.2f | place error %5.1f%% (between wirings %4.1f%%)",
		name, g, re, lo, hi, rp, (rp / re - 1) * 100, se, sp, rms(mp, me, G), rms(e[0].map, e[1].map, G));
	if (period > 1) printf(" | timing error %5.1f%% (between wirings %4.1f%%)", rms(tp, te, period), rms(e[0].psth, e[1].psth, period));
	puts("");
	fflush(stdout);
}

int main(int argc, char **argv) {
	const char *cmd = argc > 1 ? argv[1] : "";
	int K = argc > 2 ? atoi(argv[2]) : 1000, g = argc > 3 ? atoi(argv[3]) : 64;
	if (getenv("ROM")) load(getenv("ROM"));
	gpu = rom && getenv("GPU");
	if (!strcmp(cmd, "steady")) {
		double drive[] = {0.5, 1, 2, 4};
		for (int i = 0; i < 4; i++) {
			Net n = cortex(1024, 1024, K, 100);
			n.hz = drive[i];
			char s[40]; snprintf(s, 40, "steady, drive %.1f Hz", drive[i]);
			compare(s, n, g, 1000, 1);
		}
	} else if (!strcmp(cmd, "change")) {
		Net n = cortex(1024, 1024, K, 100);
		n.hz = 1.5; n.burst = 200;
		compare("sudden bursts", n, g, 2000, 200);
		n = cortex(1024, 1024, K, 100);
		n.hz = 6; n.lit = 8;
		compare("one strip driven", n, g, 1000, 1);
	} else if (!strcmp(cmd, "hard")) {
		Net n = cortex(1024, 1024, K, 100);
		n.hz = 1.5; n.burst = 200;
		compare("sudden bursts", n, g, 2000, 200);
		n.burst = 0; n.hz = 4;
		compare("steady, drive 4.0 Hz", n, g, 1000, 1);
		n.hz = 0.5;
		compare("steady, drive 0.5 Hz", n, g, 1000, 1);
	} else if (!strcmp(cmd, "big")) { // four times the sheet, for groups of 512 x 512
		Net n = cortex(2048, 2048, K, 100);
		n.hz = 1.5; n.burst = 200;
		compare("sudden bursts, 4M", n, g, 1000, 200);
		n.burst = 0; n.hz = 4;
		compare("steady 4.0 Hz, 4M", n, g, 500, 1);
	} else if (!strcmp(cmd, "size")) {
		for (int side = 4096; side <= (argc > 4 ? atoi(argv[4]) : gpu ? 524288 : 32768); side *= 2) {
			if (side > 293000) side = 293120; // 85.9 billion
			Net n = cortex(side, side, K, 100);
			if (gpu) {
				Gpu *u = gpu_new(&n, g, rom);
				gpu_step(u, 100);
				int T = 400;
				double start = now();
				for (int t = 0; t < T; t += 20) gpu_step(u, 20);
				double ms = (now() - start) / T, N = (double)side * side;
				printf("%s: %13.0f neurons (%.3f%% of a human brain) in %.0f groups: %8.3f ms per 1 ms tick, %6.0f MB, %.3f Hz\n", gpu_name(u), N, N / 8.6e10 * 100, N / g / g, ms, gpu_bytes(u) / 1e6, gpu_spikes(u) * 1000 / N);
				fflush(stdout);
				gpu_free(u);
				continue;
			}
			Pop *p = groups_new(&n, g);
			for (int t = 0; t < 20; t++) pop_step(p);
			double start = now();
			int T = 40;
			for (int t = 0; t < T; t++) pop_step(p);
			double ms = (now() - start) / T, N = (double)side * side;
			printf("%13.0f neurons (%.3f%% of a human brain) in %.0f groups: %9.3f ms per 1 ms tick, %8.0f MB\n", N, N / 8.6e10 * 100, N / g / g, ms, pop_bytes(p) / 1e6);
			fflush(stdout);
			pop_free(p);
		}
	} else if (!strcmp(cmd, "long") && gpu) { // does the speed last?
		Net n = cortex(293120 / g * g / TW * TW, 293120 / g * g / TW * TW, K, 100);
		Gpu *u = gpu_new(&n, g, rom);
		double begin = now(), N = (double)n.W * n.H;
		for (int part = 0; part < 6; part++) {
			double start = now();
			int t = 0;
			for (; now() - start < 5000; t += 20) gpu_step(u, 20);
			printf("%2.0f s in: %.0f neurons, %.3f ms per 1 ms tick\n", (now() - begin) / 1000, N, (now() - start) / t);
			fflush(stdout);
		}
		gpu_free(u);
	} else puts("popbench steady|change|hard|big|size|long [synapses] [group side] [side]");
}
