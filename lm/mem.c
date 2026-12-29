// Lazy synapse memory: a next-character predictor with no stored wiring.
//
// A "neuron" is a context (the last 0..7 characters), found by hashing, so none of
// the wiring is stored. It gets a synapse to a character only when the prediction
// was surprising. All synapses live in one table of fixed size, 4 bytes each; when
// a bucket is full the weakest one is forgotten. Learning is a local delta rule.
// An optional base prediction (another model's) is corrected rather than replaced.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum { ORDERS = 8, WAYS = 4 };

typedef struct { uint16_t tag; __fp16 w; } Syn;
typedef struct { Syn *s; uint64_t buckets, salt; int V; float eta, tau, a[ORDERS]; } Mem;

static uint64_t mix(uint64_t x) {
	x ^= x >> 30; x *= 0xbf58476d1ce4e5b9u;
	x ^= x >> 27; x *= 0x94d049bb133111ebu;
	return x ^ x >> 31;
}

Mem *mem_new(uint64_t bytes, uint64_t salt, int V, float eta, float tau) {
	Mem *m = calloc(1, sizeof *m);
	m->buckets = bytes / (WAYS * sizeof(Syn));
	m->s = calloc(m->buckets * WAYS, sizeof(Syn));
	m->salt = salt; m->V = V; m->eta = eta; m->tau = tau;
	for (int k = 0; k < ORDERS; k++) m->a[k] = 1;
	return m;
}

void mem_free(Mem *m) { free(m->s); free(m); }

static Syn *find(const Mem *m, uint64_t key) {
	Syn *b = m->s + key % m->buckets * WAYS;
	uint16_t tag = key >> 48 | 1;
	for (int i = 0; i < WAYS; i++)
		if (b[i].tag == tag) return b + i;
	return 0;
}

static Syn *grow(Mem *m, uint64_t key) {
	Syn *b = m->s + key % m->buckets * WAYS, *weakest = b;
	for (int i = 0; i < WAYS; i++) {
		if (!b[i].tag) { weakest = b + i; break; }
		if (fabsf((float)b[i].w) < fabsf((float)weakest->w)) weakest = b + i;
	}
	weakest->tag = key >> 48 | 1;
	weakest->w = 0;
	return weakest;
}

// Predicts text[first .. first+count), one character at a time, learning if asked.
// base, if given, holds count x V scores to start from.
void mem_run(Mem *m, const uint8_t *text, long first, long count, const float *base, int learn, double *bits, long *right) {
	int V = m->V;
	for (long t = first; t < first + count; t++) {
		uint64_t h[ORDERS], key[ORDERS][128];
		Syn *at[ORDERS][128];
		float val[ORDERS][128], z[128], p[128];
		h[0] = mix(m->salt + 1);
		for (int k = 1; k < ORDERS; k++) h[k] = t >= k ? mix(h[k - 1] ^ (text[t - k] + 1) * 0x9e3779b97f4a7c15u) : h[k - 1] + 1;
		int best = 0;
		float top = -1e30f;
		for (int c = 0; c < V; c++) {
			z[c] = base ? base[(t - first) * V + c] : 0;
			for (int k = 0; k < ORDERS; k++) {
				key[k][c] = mix(h[k] ^ (c + 1) * 0xd6e8feb86659fd93u);
				at[k][c] = find(m, key[k][c]);
				val[k][c] = at[k][c] ? (float)at[k][c]->w : 0;
				z[c] += m->a[k] * val[k][c];
			}
			if (z[c] > top) { top = z[c]; best = c; }
		}
		float sum = 0;
		for (int c = 0; c < V; c++) sum += p[c] = expf(z[c] - top);
		for (int c = 0; c < V; c++) p[c] /= sum;
		int y = text[t];
		*bits -= log2f(p[y] + 1e-12f);
		*right += best == y;
		if (!learn) continue;
		if (p[y] < m->tau) // surprised: make the missing synapses, to what happened and what was wrongly expected
			for (int k = 0; k < ORDERS; k++) {
				if (!at[k][y]) at[k][y] = grow(m, key[k][y]);
				if (best != y && !at[k][best]) at[k][best] = grow(m, key[k][best]);
			}
		for (int c = 0; c < V; c++) {
			float err = (c == y) - p[c];
			if (c != y && p[c] < .02f) continue;
			for (int k = 0; k < ORDERS; k++) {
				Syn *e = at[k][c];
				if (e && e->tag == (uint16_t)(key[k][c] >> 48 | 1)) // it may just have been forgotten
					e->w = fminf(30, fmaxf(-30, (float)e->w + m->eta * err));
			}
		}
		for (int k = 0; k < ORDERS; k++) { // how much to trust each context length
			float g = val[k][y];
			for (int c = 0; c < V; c++) g -= p[c] * val[k][c];
			m->a[k] = fmaxf(0, m->a[k] + .002f * g);
		}
	}
}

// Scores for the character that would come after text[0 .. n), for writing.
void mem_next(const Mem *m, const uint8_t *text, long n, const float *base, float *z) {
	uint64_t h = mix(m->salt + 1);
	for (int c = 0; c < m->V; c++) z[c] = base ? base[c] : 0;
	for (int k = 0; k < ORDERS; k++) {
		if (k) h = n >= k ? mix(h ^ (text[n - k] + 1) * 0x9e3779b97f4a7c15u) : h + 1;
		for (int c = 0; c < m->V; c++) {
			const Syn *e = find(m, mix(h ^ (c + 1) * 0xd6e8feb86659fd93u));
			if (e) z[c] += m->a[k] * (float)e->w;
		}
	}
}

// What has to be kept to use it: the table and the trust in each context length.
int mem_save(const Mem *m, const char *path) {
	FILE *f = fopen(path, "wb");
	if (!f) return -1;
	uint64_t head[3] = {m->buckets, m->salt, (uint64_t)m->V};
	size_t n = m->buckets * WAYS;
	int ok = fwrite(head, 8, 3, f) == 3 && fwrite(m->a, 4, ORDERS, f) == ORDERS && fwrite(m->s, sizeof(Syn), n, f) == n;
	return fclose(f) || !ok ? -1 : 0;
}

Mem *mem_load(const char *path) {
	FILE *f = fopen(path, "rb");
	if (!f) return 0;
	Mem *m = calloc(1, sizeof *m);
	uint64_t head[3];
	int ok = fread(head, 8, 3, f) == 3 && fread(m->a, 4, ORDERS, f) == ORDERS;
	if (ok) {
		m->buckets = head[0]; m->salt = head[1]; m->V = head[2];
		m->s = malloc(m->buckets * WAYS * sizeof(Syn));
		ok = m->s && fread(m->s, sizeof(Syn), m->buckets * WAYS, f) == m->buckets * WAYS;
	}
	fclose(f);
	if (!ok) { free(m->s); free(m); return 0; }
	return m;
}
