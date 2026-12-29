// Using the models at full speed, so the speeds can be compared fairly: everything
// in C, and the transformer keeps each earlier position's keys and values instead of
// working the whole window out again for every character. Its window restarts every
// 32 characters exactly as the scoring does, so its predictions are the ones the
// accuracy numbers were measured on. Built together with mem.c.
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { L = 64, LAYERS = 2 };

typedef struct {
	int V, d, nh;
	const float *w[2 + 10 * LAYERS + 3]; // the order seed.py keeps them in
	float *k, *v;                        // [LAYERS][L][d]
	long start;
	int done;
} Net;

void mem_next(const void *mem, const uint8_t *text, long n, const float *base, float *z);

Net *net_new(int V, int d, int nh, const float **w) {
	Net *m = calloc(1, sizeof *m);
	m->V = V, m->d = d, m->nh = nh, m->start = -1;
	memcpy(m->w, w, sizeof m->w);
	m->k = malloc(sizeof(float) * LAYERS * L * d);
	m->v = malloc(sizeof(float) * LAYERS * L * d);
	return m;
}

// y = x W, where W is in x out
static void mul(const float *x, const float *W, int in, int out, float *y) {
	cblas_sgemv(CblasRowMajor, CblasTrans, in, out, 1, W, out, x, 1, 0, y, 1);
}

static void norm(const float *x, const float *g, const float *b, float *y, int d) {
	float mu = 0, var = 0;
	for (int i = 0; i < d; i++) mu += x[i];
	mu /= d;
	for (int i = 0; i < d; i++) var += (x[i] - mu) * (x[i] - mu);
	float r = 1 / sqrtf(var / d + 1e-5f);
	for (int i = 0; i < d; i++) y[i] = (x[i] - mu) * r * g[i] + b[i];
}

// Work out position t, whose character is c; scores too if asked.
static void step(Net *m, int c, int t, float *scores) {
	int d = m->d, dh = d / m->nh;
	float h[d], a[d], qkv[3 * d], o[d], add[d], r[4 * d], s[L];
	for (int i = 0; i < d; i++) h[i] = m->w[0][c * d + i] + m->w[1][t * d + i];
	for (int l = 0; l < LAYERS; l++) {
		const float *const *w = m->w + 2 + 10 * l;
		float *K = m->k + l * L * d, *V = m->v + l * L * d;
		norm(h, w[0], w[1], a, d);
		mul(a, w[2], d, 3 * d, qkv);
		memcpy(K + t * d, qkv + d, sizeof(float) * d);
		memcpy(V + t * d, qkv + 2 * d, sizeof(float) * d);
		for (int j = 0; j < d; j += dh) { // one head at a time
			cblas_sgemv(CblasRowMajor, CblasNoTrans, t + 1, dh, 1 / sqrtf(dh), K + j, d, qkv + j, 1, 0, s, 1);
			float top = s[0], sum = 0;
			for (int i = 1; i <= t; i++) top = fmaxf(top, s[i]);
			for (int i = 0; i <= t; i++) sum += s[i] = expf(s[i] - top);
			for (int i = 0; i <= t; i++) s[i] /= sum;
			cblas_sgemv(CblasRowMajor, CblasTrans, t + 1, dh, 1, V + j, d, s, 1, 0, o + j, 1);
		}
		mul(o, w[3], d, d, add);
		for (int i = 0; i < d; i++) h[i] += add[i];
		norm(h, w[4], w[5], a, d);
		mul(a, w[6], d, 4 * d, r);
		for (int i = 0; i < 4 * d; i++) r[i] = fmaxf(r[i] + w[7][i], 0);
		mul(r, w[8], 4 * d, d, add);
		for (int i = 0; i < d; i++) h[i] += add[i] + w[9][i];
	}
	if (scores) {
		const float *const *last = m->w + 2 + 10 * LAYERS;
		norm(h, last[0], last[1], a, d);
		cblas_sgemv(CblasRowMajor, CblasNoTrans, m->V, d, 1, m->w[0], d, a, 1, 0, scores, 1);
		for (int i = 0; i < m->V; i++) scores[i] += last[2][i];
	}
}

// Scores for the character after text[0 .. n).
void net_next(Net *m, const uint8_t *text, long n, float *scores) {
	long start = n >= L / 2 + 1 ? (n - L / 2 - 1) / (L / 2) * (L / 2) : 0;
	if (start != m->start) m->start = start, m->done = 0;
	for (; m->done < n - start; m->done++)
		step(m, text[start + m->done], m->done, m->done == n - start - 1 ? scores : 0);
}

// Predict text[from .. from + n) one character at a time, with a transformer, a
// memory, or both; returns how many were right.
long predict(Net *net, const void *mem, int V, const uint8_t *text, long from, long n) {
	float base[V], z[V];
	long right = 0;
	for (long t = from; t < from + n; t++) {
		float *out = z;
		if (net) net_next(net, text, t, base), out = base;
		if (mem) {
			if (net) {
				float top = base[0];
				for (int c = 1; c < V; c++) top = fmaxf(top, base[c]);
				for (int c = 0; c < V; c++) base[c] -= top;
			}
			mem_next(mem, text, t, net ? base : 0, z), out = z;
		}
		int best = 0;
		for (int c = 1; c < V; c++)
			if (out[c] > out[best]) best = c;
		right += best == text[t];
	}
	return right;
}
