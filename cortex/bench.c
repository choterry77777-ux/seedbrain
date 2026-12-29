#include "net.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

typedef struct { double ms, rate, events; int64_t bytes; uint64_t dig; double reached; } Out;

static Out run(const Net *n, int stored, int warm, int ticks, int reward) {
	Eng *e = eng_new(n, stored);
	Out o = {0};
	double start = 0;
	for (int t = 0; t < warm + ticks; t++) {
		if (t == warm) start = now();
		eng_step(e, reward && t % 50 == 0 ? (t % 100 ? 1 : -1) : 0);
		if (t >= warm) { Stats s = eng_stats(e); o.rate += s.spikes; o.events += s.events; }
	}
	o.ms = (now() - start) / ticks;
	double N = (double)n->W * n->H;
	o.rate *= 1000 / N / ticks; o.events /= ticks;
	o.bytes = eng_stats(e).bytes;
	o.dig = eng_digest(e);
	o.reached = eng_reached(e);
	eng_free(e);
	return o;
}

// Choose the outside drive that gives the wanted mean rate.
static double tune(Net *n, double want) {
	double lo = 0, hi = want * 2, r = 0;
	for (int i = 0; i < 9; i++) {
		n->hz = (lo + hi) / 2;
		r = run(n, 0, 200, 200, 0).rate;
		if (r > want) hi = n->hz; else lo = n->hz;
	}
	return r;
}

static void versus(const char *name, Net *n, double want, int reward) {
	tune(n, want);
	Out c = run(n, 1, 300, 300, reward), s = run(n, 0, 300, 300, reward);
	printf("%-26s %5.2f Hz  reached %5.1f%%/tick | conv %7.3f ms %7.0f MB | stamp %7.3f ms %6.0f MB | %5.1fx faster %6.1fx smaller  same=%s\n",
		name, s.rate, s.reached * 100, c.ms, c.bytes / 1e6, s.ms, s.bytes / 1e6, c.ms / s.ms, (double)c.bytes / s.bytes, c.dig == s.dig ? "yes" : "NO");
	fflush(stdout);
}

typedef struct { int W, n; int *last; double *sum, *sq; int *cnt; int t; uint16_t *bin; int nb; } Rec;
static void rec(void *u, int x, int y) {
	Rec *r = u; int i = y * r->W + x;
	if (r->last[i]) { double d = r->t - r->last[i]; r->sum[i] += d; r->sq[i] += d * d; r->cnt[i]++; }
	r->last[i] = r->t;
	int j = i % 997 ? -1 : i / 997; // a scattered sample for pair correlations
	if (j >= 0 && j < 60) r->bin[j * r->nb + r->t / 10]++;
}

int main(int argc, char **argv) {
	const char *cmd = argc > 1 ? argv[1] : "";
	if (!strcmp(cmd, "cond")) {
		int only = argc > 2 ? atoi(argv[2]) : -1;
		struct { const char *name; int W, H, K, s; } c[] = {{"262k x 1000, narrow", 512, 512, 1000, 32}, {"262k x 1000, wide", 512, 512, 1000, 100}, {"131k x 7000, wide", 512, 256, 7000, 100}};
		double hz[] = {1, 2, 5};
		for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) if (only < 0 || only == i) {
			Net n = cortex(c[i].W, c[i].H, c[i].K, c[i].s);
			versus(c[i].name, &n, hz[j], 0);
		}
		if (only < 0 || only == 3) {
			Net n = cortex(512, 512, 1000, 32);
			n.burst = 200;
			versus("  bursts", &n, 5, 0);
			n = cortex(512, 512, 1000, 32);
			for (int i = 0; i < 2; i++) { n.t[i].plastic = 1; n.t[i].a1 = 3; n.t[i].b1 = -3; n.t[i].forget = 1; }
			versus("  reward learning", &n, 2, 1);
			n = cortex(512, 512, 1000, 32);
			n.a[0].hebb = 1; n.a[0].a0 = 2; n.a[0].b0 = -2; n.t[0].forget = 1;
			versus("  timing learning, fades", &n, 2, 0);
			n.t[0].forget = 0;
			versus("  timing learning, forever", &n, 2, 0);
		}
	} else if (!strcmp(cmd, "size")) {
		double hz = argc > 2 ? atof(argv[2]) : 1;
		int most = argc > 3 ? atoi(argv[3]) : 8192, K = argc > 4 ? atoi(argv[4]) : 1000, s = argc > 5 ? atoi(argv[5]) : 32;
		Net n = cortex(1024, 1024, K, s);
		tune(&n, hz);
		for (int side = 1024; side <= most; side *= 2) for (int h = 1; h <= 2; h++) {
			if (side == most && h == 2) break;
			n.W = side * h; n.H = side;
			Out o = run(&n, 0, 60, side > 8192 ? 40 : 200, 0);
			double N = (double)n.W * n.H;
			printf("%11.0f neurons x %d, %.2f Hz: %8.2f ms per 1 ms tick  %8.0f MB  %6.2f G synapse events/s  (%.4f%% of a human brain's neurons)\n",
				N, K, o.rate, o.ms, o.bytes / 1e6, o.events / o.ms / 1e6, N / 8.6e10 * 100);
			fflush(stdout);
		}
	} else if (!strcmp(cmd, "shapes")) { // does sharing axon shapes change how the network behaves?
		int Ms[] = {16, 256, 65536};
		double hz = argc > 2 ? atof(argv[2]) : 2;
		Net base = cortex(256, 256, 1000, 32);
		base.M = 1024;
		tune(&base, hz);
		for (int m = 0; m < 3; m++) for (int seed = 0; seed < 3; seed++) {
			Net n = base;
			n.M = Ms[m]; n.seed = 100 + seed;
			Eng *e = eng_new(&n, 0);
			int N = n.W * n.H, T = 6000;
			Rec r = {.W = n.W, .last = calloc(N, 4), .sum = calloc(N, 8), .sq = calloc(N, 8), .cnt = calloc(N, 4), .nb = T / 10};
			r.bin = calloc(60 * r.nb, 2);
			double tot = 0, ps = 0, pq = 0;
			for (r.t = 1; r.t < T; r.t++) {
				eng_step(e, 0);
				double s = eng_stats(e).spikes;
				tot += s; ps += s; pq += s * s;
				eng_spiked(e, rec, &r);
			}
			double cv = 0, corr = 0; int k = 0, pairs = 0;
			for (int i = 0; i < N; i++) if (r.cnt[i] > 4) {
				double a = r.sum[i] / r.cnt[i], v = r.sq[i] / r.cnt[i] - a * a;
				cv += sqrt(v) / a; k++;
			}
			for (int i = 0; i < 60; i++) for (int j = 0; j < i; j++) {
				double a = 0, b = 0, aa = 0, bb = 0, ab = 0;
				for (int q = 0; q < r.nb; q++) { double x = r.bin[i * r.nb + q], y = r.bin[j * r.nb + q]; a += x; b += y; aa += x * x; bb += y * y; ab += x * y; }
				double va = aa - a * a / r.nb, vb = bb - b * b / r.nb;
				if (va > 0 && vb > 0) { corr += (ab - a * b / r.nb) / sqrt(va * vb); pairs++; }
			}
			ps /= T; pq = pq / T - ps * ps;
			printf("%6d shapes seed %d: rate %.3f Hz  irregularity (CV) %.3f  pair correlation %+.4f  population swing (var/mean) %.2f\n",
				n.M, seed, tot * 1000 / N / T, cv / k, corr / pairs, pq / ps);
			fflush(stdout);
			eng_free(e); free(r.last); free(r.sum); free(r.sq); free(r.cnt); free(r.bin);
		}
	} else {
		puts("bench cond [0-3] | size [hz] [side] [synapses] [field] | shapes [hz]");
	}
}
