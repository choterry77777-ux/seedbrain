// The definition of the model, written to be read rather than to be fast.
#include "cortex.h"
#include <string.h>

typedef struct { int x, y, d, gap, at; } Fire;
struct Ref {
	Net n;
	int t, *v, *age, *owed, *d, *E, *I;
	int8_t *syn[4];
	uint8_t *w[4]; // syn() looked up once per shape
	Fire *f;
	int nf, cap;
	int64_t spikes;
};

Ref *ref_new(const Net *n) {
	Ref *r = calloc(1, sizeof *r);
	size_t N = (size_t)n->W * n->H;
	r->n = *n;
	r->v = calloc(N, 4); r->age = malloc(N * 4); r->owed = calloc(N, 4); r->d = calloc(N, 4);
	r->E = malloc(N * 4); r->I = malloc(N * 4);
	for (size_t i = 0; i < N; i++) r->age[i] = AGE;
	for (int a = 0; a < n->na; a++) {
		int s = n->a[a].s, c = 2 * s + 1;
		r->w[a] = malloc((size_t)n->M * c * c);
		for (int m = 0; m < n->M; m++) for (int k = 0; k < c * c; k++) r->w[a][(size_t)m * c * c + k] = syn(n, a, m, k % c - s, k / c - s);
	}
	for (int a = 0; a < n->na; a++)
		if (n->a[a].hebb) r->syn[a] = calloc(N, (2 * n->a[a].s + 1) * (2 * n->a[a].s + 1));
	return r;
}

void ref_step(Ref *r, int reward) {
	const Net *n = &r->n;
	int N = n->W * n->H, t = ++r->t, kept = 0;
	if (t % EPOCH == 0) {
		for (int i = 0; i < N; i++) r->d[i] = fade1(r->d[i], n->t[type_at(n, i % n->W, i / n->W)].forget);
		for (int a = 0; a < n->na; a++) {
			size_t c = (2 * n->a[a].s + 1) * (2 * n->a[a].s + 1);
			if (r->syn[a]) for (size_t k = 0; k < N * c; k++) r->syn[a][k] = fade1(r->syn[a][k], n->t[n->a[a].src].forget);
		}
	}
	memset(r->E, 0, N * 4); memset(r->I, 0, N * 4);
	for (int j = 0; j < r->nf; j++) {
		Fire f = r->f[j];
		int ty = type_at(n, f.x, f.y);
		for (int a = 0; a < n->na; a++) {
			const Axon *q = &n->a[a];
			if (q->src != ty || f.at + q->delay != t) continue;
			int m = shape_at(n, a, f.x, f.y), k = 0;
			for (int dy = -q->s; dy <= q->s; dy++) for (int dx = -q->s; dx <= q->s; dx++, k++) {
				int x = f.x + q->ox + dx, y = f.y + q->oy + dy, w = r->w[a][(size_t)m * (2 * q->s + 1) * (2 * q->s + 1) + k];
				if (!w || x < 0 || y < 0 || x >= n->W || y >= n->H) continue;
				int to = y * n->W + x;
				w += f.d;
				if (q->hebb) {
					int8_t *p = &r->syn[a][(size_t)(f.y * n->W + f.x) * ((2 * q->s + 1) * (2 * q->s + 1)) + k];
					*p = clampi(*p + hebb(q, r->age[to], f.gap), -127, 127);
					w += *p;
				}
				w = clampi(w, 0, 255);
				if (n->t[ty].inh) r->I[to] += w; else r->E[to] += w;
			}
		}
		if (t - f.at < RING) r->f[kept++] = f;
	}
	r->nf = kept;
	for (int ty = 0; ty < n->H / TH; ty++) for (int tx = 0; tx < n->W / TW; tx++) {
		int tile = ty * (n->W / TW) + tx;
		for (int i = pokes(n, tile, t); i-- > 0;) {
			int p = poke_at(n, tile, t, i);
			r->E[(ty * TH + p / TW) * n->W + tx * TW + p % TW] += POKE;
		}
	}
	r->spikes = 0;
	for (int i = 0; i < N; i++) {
		int x = i % n->W, y = i / n->W;
		const Type *q = &n->t[type_at(n, x, y)];
		int v = (int)((unsigned)(r->v[i] * q->keep + (1 << 30)) >> 8) - (1 << 22); // floor
		v = clampi(v + clampi(r->E[i], 0, 65535), -32768, 32767);
		v = clampi(v - clampi(r->I[i], 0, 32767), VMIN, 32767);
		if (r->age[i] < REFR) v = 0;
		int old = r->age[i];
		r->age[i] = clampi(old + 1, 0, AGE);
		if (v >= q->thr) {
			v = r->age[i] = 0;
			if (q->plastic) {
				int o = r->owed[i];
				r->d[i] = clampi(r->d[i] + (o > 0 ? q->a1 * o : -q->b1 * o), -255, 255);
				r->owed[i] = 0;
			}
			if (r->nf == r->cap) r->f = realloc(r->f, (r->cap = r->cap * 2 + 64) * sizeof(Fire));
			r->f[r->nf++] = (Fire){x, y, r->d[i], old + 1, t};
			r->spikes++;
		}
		r->v[i] = v;
		if (reward && q->plastic && r->age[i] <= WIN) r->owed[i] = clampi(r->owed[i] + reward, -4, 4);
	}
}

uint64_t ref_digest(Ref *r) {
	const Net *n = &r->n;
	uint64_t h = 0;
	for (int i = 0; i < n->W * n->H; i++) {
		h += dig_neuron(i % n->W, i / n->W, r->v[i], r->age[i], r->owed[i], r->d[i]);
		for (int a = 0; a < n->na; a++) if (r->syn[a]) {
			int s = n->a[a].s, c = 2 * s + 1;
			for (int k = 0; k < c * c; k++) {
				int d = r->syn[a][(size_t)i * (c * c) + k];
				if (d) h += dig_syn(i % n->W, i / n->W, a, k % c - s, k / c - s, d);
			}
		}
	}
	return h;
}
int64_t ref_spikes(Ref *r) { return r->spikes; }
int64_t ref_changed(Ref *r) {
	int64_t c = 0;
	for (int i = 0; i < r->n.W * r->n.H; i++) c += r->d[i] != 0;
	for (int a = 0; a < 4; a++) if (r->syn[a]) {
		size_t k = 2 * r->n.a[a].s + 1;
		for (size_t i = 0; i < r->n.W * r->n.H * k * k; i++) c += r->syn[a][i] != 0;
	}
	return c;
}
void ref_free(Ref *r) {
	for (int a = 0; a < 4; a++) { free(r->syn[a]); free(r->w[a]); }
	free(r->v); free(r->age); free(r->owed); free(r->d); free(r->E); free(r->I); free(r->f); free(r);
}
