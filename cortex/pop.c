// The sheet as groups instead of neurons. Each g x g block of sites holds, per
// cell type, the share of its neurons at every voltage. Spikes of single neurons
// are gone; what should survive is how many fire, when, where, and how noisily.
#include "pop.h"
#include <dispatch/dispatch.h>
#include <math.h>
#include <string.h>

#ifndef DV
#define DV 64 // width of a voltage bin
#endif
enum { BINS = 9216 / DV, PAD = BINS + 16, KMAX = 2 * PAD };

// shares by voltage (nothing below bin lo), and still resting after a spike
typedef struct { float p[BINS], r[3]; int lo; } Dens;

// Neurons differ in how many inputs they happen to have. CLASSES of them stand for
// the few, the usual and the many (Gauss-Hermite points of a normal spread).
#ifndef CLASSES
#define CLASSES 3
#endif
#if CLASSES == 3
static const float off[3] = {0, -1.7320508f, 1.7320508f}, part[3] = {2 / 3.f, 1 / 6.f, 1 / 6.f};
#elif CLASSES == 5
static const float off[5] = {0, -1.3556262f, 1.3556262f, -2.8569700f, 2.8569700f}, part[5] = {.5333333f, .2220759f, .2220759f, .0112574f, .0112574f};
#else
static const float off[1] = {0}, part[1] = {1};
#endif

// The same step on a group described by MODES numbers: how much of each typical
// shape its shares are made of. Matrices are tabulated by excitatory and
// inhibitory input (on square-root axes) and blended between table points.
struct Rom {
	int modes, side;
	float umax[2];
	float start[MODES], rest[MODES], awake[MODES]; // initial state; all just fired; row giving the awake share
	float shift[MODES][MODES];                     // the resting neurons' clock
	float force[MODES][MODES];                     // everyone awake fires
	float cell[][MODES + 1][MODES];                // per table point: the step's matrix, then row giving the share that stays
};

struct Pop {
	Net n;
	int g, W, H, t;
	int N[2];                // neurons of each type per group
	Dens *d[2];
	float *fired[2];         // RING layers of spikes per group
	float *in[4], *tmp;      // arrivals per neuron along each axon
	float *kx[4], *ky[4];
	int lx[4], ly[4], nx[4], ny[4];
	float wm[4], wv[4];      // mean and mean square weight
	float K[2];              // inputs per neuron, by sign
	const Rom *rom;
	float *c;                // rom: MODES numbers per group instead of d
};

// Chance that a spike from a random site of group 0 lands in group j, one axis.
float *pop_axis(int g, int s, int off, int *first, int *count) {
	int lo = (int)floor((double)(off - s) / g), hi = (int)floor((double)(g - 1 + off + s) / g);
	*first = lo; *count = hi - lo + 1;
	float *k = calloc(*count, sizeof *k);
	double all = (double)(s + 1) * (s + 1) * g;
	for (int x = 0; x < g; x++) for (int d = -s; d <= s; d++)
		k[(int)floor((double)(x + off + d) / g) - lo] += (s + 1 - abs(d)) / all;
	return k;
}

Pop *pop_new(const Net *n, int g) {
	Pop *p = calloc(1, sizeof *p);
	p->n = *n; p->g = g; p->W = n->W / g; p->H = n->H / g;
	size_t G = (size_t)p->W * p->H;
	for (int k = 0; k < 2; k++) {
		p->N[k] = (int)round(g * g * (k ? 256 - n->t[0].share : n->t[0].share) / 256.0);
		p->d[k] = calloc(G * CLASSES, sizeof(Dens));
		p->fired[k] = calloc(G * RING, sizeof(float));
		for (size_t i = 0; i < G * CLASSES; i++) { int z = BINS - n->t[k].thr / DV; p->d[k][i].p[z] = 1; p->d[k][i].lo = z; }
	}
	p->tmp = calloc(G, sizeof(float));
	for (int a = 0; a < n->na; a++) {
		const Axon *q = &n->a[a];
		p->in[a] = calloc(G, sizeof(float));
		p->K[n->t[q->src].inh] += q->fan * (q->src ? 256 - n->t[0].share : n->t[0].share) / 256.f;
		p->kx[a] = pop_axis(g, q->s, q->ox, &p->lx[a], &p->nx[a]);
		p->ky[a] = pop_axis(g, q->s, q->oy, &p->ly[a], &p->ny[a]);
		for (int j = 0; j < 128; j++) {
			int w = q->w * (192 + j) >> 8;
			w = w < 1 ? 1 : w > 255 ? 255 : w;
			p->wm[a] += w / 128.f; p->wv[a] += w * w / 128.f;
		}
	}
	return p;
}

static float normal(uint32_t a, uint32_t b, uint32_t c) {
	float u = (h32(a, b, c) + 1.f) / 4294967808.f, v = h32(a, b, c + 1) / 4294967296.f;
	return sqrtf(-2 * logf(u)) * cosf(6.2831853f * v);
}

// A whole number of spikes with the given mean.
static float draw(float mean, float most, uint32_t a, uint32_t b, uint32_t c) {
	float k = 0;
	if (mean >= most * .999f) return floorf(mean) + (h32(a, b, c) / 4294967296.f < mean - floorf(mean));
	if (mean > 12) k = roundf(mean + sqrtf(mean * fmaxf(0, 1 - mean / most)) * normal(a, b, c));
	else {
		float f = most > 0 ? fminf(mean / most, .999f) : 0, u = h32(a, b, c) / 4294967296.f, q = expf(most * log1pf(-f)), s = q;
		while (u > s && k < 80 && k < most) { q *= (most - k) / (k + 1) * f / (1 - f); s += q; k++; }
	}
	return k < 0 ? 0 : k > most ? most : k;
}

#define APPLY(count, ...) dispatch_apply(count, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i_) { int i = (int)i_; __VA_ARGS__ })

static void spread(Pop *p, int a) {
	const Axon *q = &p->n.a[a];
	int W = p->W, H = p->H;
	size_t G = (size_t)W * H;
	const float *f = p->fired[q->src] + G * ((p->t - q->delay) & (RING - 1));
	float *tmp = p->tmp, *out = p->in[a], per = (float)q->fan / (p->g * p->g);
	APPLY(H, {
		float *o = tmp + (size_t)i * W;
		const float *s = f + (size_t)i * W;
		memset(o, 0, W * sizeof *o);
		for (int j = 0; j < p->nx[a]; j++) {
			int sh = p->lx[a] + j, lo = sh > 0 ? sh : 0, hi = sh < 0 ? W + sh : W;
			float k = p->kx[a][j];
			for (int x = lo; x < hi; x++) o[x] += k * s[x - sh];
		}
	});
	APPLY(H, {
		float *o = out + (size_t)i * W;
		memset(o, 0, W * sizeof *o);
		for (int j = 0; j < p->ny[a]; j++) {
			int y = i - p->ly[a] - j;
			if (y < 0 || y >= H) continue;
			const float *s = tmp + (size_t)y * W;
			float k = p->ky[a][j] * per;
			for (int x = 0; x < W; x++) o[x] += k * s[x];
		}
	});
}

typedef struct { int lo, hi; float w[KMAX + 1]; } Kernel; // chance of a jump of j bins, at w[j + PAD]

// Add a bump of the given mass, mean and variance (in bins).
static void bump(Kernel *k, float mass, float mu, float var) {
	int c = (int)floorf(mu + .5f), R = 1;
	float f = mu - c;
	if (var < .8f) R = 1; else { R = (int)ceilf(4.5f * sqrtf(var)); if (R > PAD / 2) R = PAD / 2; }
	c = c < -PAD + R ? -PAD + R : c > PAD - R ? PAD - R : c;
	float *w = k->w + PAD + c;
	if (var < .8f) { // three bins that carry exactly this mean and variance
		float q = fmaxf(var + f * f, fabsf(f));
		w[-1] += mass * (q - f) / 2; w[0] += mass * (1 - q); w[1] += mass * (q + f) / 2;
	} else {
		float g[PAD + 1], sum = 0;
		for (int j = -R; j <= R; j++) { float z = j - f; sum += g[j + R] = expf(-.5f * z * z / var); }
		for (int j = -R; j <= R; j++) w[j] += mass * g[j + R] / sum;
	}
	if (c - R < k->lo) k->lo = c - R;
	if (c + R > k->hi) k->hi = c + R;
}

// How one tick of input moves a voltage. Excitatory inputs are many and small, so
// their sum is close to normal; inhibitory ones are few and large, so they are counted.
// The leak rounds down, which costs half a unit a tick on average.
static void kernel(Kernel *k, float extra, float le, float we, float ve, float li, float wi, float vi) {
	memset(k, 0, sizeof *k);
	k->lo = KMAX; k->hi = -KMAX;
	const float split = 1 / 6.f; // spread already added by the leak step
	float mu = extra - .5f / DV + le * we / DV, var = le * ve / (DV * DV), jit = fmaxf(vi - wi * wi, 0) / (DV * DV);
	if (li > 12) { bump(k, 1, mu - li * wi / DV, fmaxf(var + li * vi / (DV * DV) - split, 0)); return; }
	float q = expf(-li), left = 1;
	for (int n = 0; n < 40 && left > 1e-7f; n++) {
		bump(k, q, mu - n * wi / DV, fmaxf(var + n * jit - split, 0));
		left -= q;
		q *= li / (n + 1);
	}
}

// One tick of leak and input for a set of shares: who stays below threshold and
// at which voltage. Linear in d, which is what lets rom.py compress it.
static int move(const Type *ty, const Dens *d, const Kernel *in, float *out, float *awake_, float *stay_) {
	int top = ty->thr / DV, z = BINS - top; // bin b covers voltages (b - z) * DV + [0, DV)
	float keep = ty->keep / 256.f, m[BINS + 1] = {0};

	// leak, splitting each bin's share between the two bins it lands on
	int lo = BINS;
	for (int b = d->lo; b < BINS; b++) {
		float at = (b - z + .5f) * keep - .5f + z;
		int c = (int)at;
		float f = at - c;
		m[c] += d->p[b] * (1 - f);
		m[c + 1] += d->p[b] * f;
		if (c < lo) lo = c;
	}
	m[z] += d->r[2] / 2; m[z - 1] += d->r[2] / 2; // back from rest at voltage 0, the edge of two bins
	if (z - 1 < lo) lo = z - 1;
	float awake = 0, under = 0, stay = 0;
	for (int b = lo; b < BINS; b++) awake += m[b];

	for (int j = in->lo; j <= in->hi; j++) {
		float f = in->w[j + PAD];
		if (f == 0) continue;
		int from = lo > -j ? lo : -j, to = BINS - j < BINS ? BINS - j : BINS;
		for (int b = lo; b < from && b < BINS; b++) under += f * m[b]; // pushed below the lowest bin
		float *o = out + j;
		for (int b = from; b < to; b++) o[b] += f * m[b];
	}
	out[0] += under;
	int first = lo + in->lo > 0 ? lo + in->lo : 0;
	for (int b = first; b < BINS; b++) stay += out[b];
	*awake_ = awake; *stay_ = stay;
	return first;
}

static float update(Pop *p, int k, size_t i, int cl, const Kernel *in, float force) {
	Dens *d = &p->d[k][i * CLASSES + cl];
	const Type *ty = &p->n.t[k];
	float N = p->N[k] * part[cl], out[BINS] = {0}, awake, stay;
	int first = move(ty, d, in, out, &awake, &stay), z = BINS - ty->thr / DV;

	// spikes: neurons that crossed by themselves, and those the outside drive forced
	uint32_t salt = p->n.seed + 900 + 8 * (k * CLASSES + cl);
	float self = (awake - stay) * (1 - force) * N, pushed = awake * force * N;
	float n = draw(self, awake * N, i, p->t, salt);
	n += draw(pushed, fmaxf(force * TS, pushed), i, p->t, salt + 4);
	n = fminf(n, floorf(awake * N));
	float fix = stay > 0 ? fmaxf(awake - n / N, 0) / stay : 0, drop = 0;
	while (first < z - 1 && drop + out[first] < 1e-8f) drop += out[first++];
	d->lo = first;
	for (int b = first; b < BINS; b++) d->p[b] = out[b] * fix;
	d->r[2] = d->r[1]; d->r[1] = d->r[0]; d->r[0] = n / N;
	return n;
}

static void rom_update(Pop *p, size_t g, int gy, int gx, float *f0, float *f1) {
	const Net *n = &p->n;
	const Rom *r = p->rom;
	float l[2] = {0}, *c = p->c + g * MODES, m[MODES + 1][MODES], out[MODES] = {0};
	for (int a = 0; a < n->na; a++) l[n->t[n->a[a].src].inh] += p->in[a][g];
	float ue = fminf(sqrtf(l[0]) / r->umax[0], .9999f) * (r->side - 1), ui = fminf(sqrtf(l[1]) / r->umax[1], .9999f) * (r->side - 1);
	int e = (int)ue, i = (int)ui;
	float x = ue - e, y = ui - i, w0 = (1 - x) * (1 - y), w1 = (1 - x) * y, w2 = x * (1 - y), w3 = x * y;
	const float *a = r->cell[e * r->side + i][0], *b = r->cell[e * r->side + i + 1][0];
	const float *d = r->cell[(e + 1) * r->side + i][0], *h = r->cell[(e + 1) * r->side + i + 1][0];
	for (int k = 0; k < (MODES + 1) * MODES; k++) m[0][k] = w0 * a[k] + w1 * b[k] + w2 * d[k] + w3 * h[k];

	float awake = 0, stay = 0;
	for (int k = 0; k < MODES; k++) { awake += r->awake[k] * c[k]; stay += m[MODES][k] * c[k]; }
	awake = fminf(fmaxf(awake, 0), 1); stay = fminf(fmaxf(stay, 0), awake);
	int tile = gy * p->g / TH * (n->W / TW) + gx * p->g / TW, t = p->t;
	float q = (float)(poke_rate(n, tile, t) / TS), all = 0;
	uint32_t salt = n->seed + 900;
	for (int k = 0; k < 2; k++, salt += 8) {
		float N = p->N[k], pushed = awake * q * N;
		float s = draw((awake - stay) * (1 - q) * N, awake * N, g, t, salt) + draw(pushed, fmaxf(q * TS, pushed), g, t, salt + 4);
		*(k ? f1 : f0) = s = fminf(s, floorf(awake * N));
		all += s;
	}
	all /= p->N[0] + p->N[1];
	// the expected step keeps every class's own firing; chance then moves a little
	// more or a little less of the whole group into rest
	float luck = all - ((awake - stay) * (1 - q) + awake * q);
	for (int j = 0; j < MODES; j++) for (int k = 0; k < MODES; k++)
		out[j] += ((1 - q) * m[j][k] + q * r->force[j][k] + r->shift[j][k]) * c[k];
	for (int k = 0; k < MODES; k++) c[k] = out[k] * (1 - luck) + luck * r->rest[k];
}

void pop_use(Pop *p, const Rom *r) {
	size_t G = (size_t)p->W * p->H;
	p->rom = r;
	p->c = malloc(G * MODES * 4);
	for (size_t i = 0; i < G; i++) memcpy(p->c + i * MODES, r->start, MODES * 4);
	for (int k = 0; k < 2; k++) { free(p->d[k]); p->d[k] = 0; }
}

// For rom.py: one group's full state, and the linear step on any vector.
int pop_len(void) { return CLASSES * (BINS + 3); }
void pop_state(const Pop *p, int i, float *x, float *le, float *li) {
	for (int c = 0; c < CLASSES; c++, x += BINS + 3) memcpy(x, &p->d[0][i * CLASSES + c], (BINS + 3) * 4);
	*le = *li = 0;
	for (int a = 0; a < p->n.na; a++) *(p->n.t[p->n.a[a].src].inh ? li : le) += p->in[a][i];
}
// The step as matrices, one per class: T[class][from][to]. In the "to" direction
// the first rest slot holds those who fire; a and s are the awake and staying shares.
void pop_matrix(const Pop *p, float le, float li, float *T, float *a, float *s) {
	enum { L = BINS + 3 };
	float w[2] = {0}, v[2] = {0};
	for (int q = 0; q < p->n.na; q++) { int k = p->n.t[p->n.a[q].src].inh; w[k] = p->wm[q]; v[k] = p->wv[q]; }
	float uneven = sqrtf(le * w[0] * le * w[0] / p->K[0] + li * w[1] * li * w[1] / p->K[1]) / DV;
	const float *we = w, *ve = v; // blocks cannot capture arrays
	APPLY(CLASSES, {
		Kernel in;
		kernel(&in, off[i] * uneven, le + 1e-9f, we[0], ve[0], li + 1e-9f, we[1], ve[1]);
		for (int from = 0; from < L; from++) {
			Dens d = {0};
			float *y = T + (i * L + from) * L;
			if (from < BINS) d.p[from] = 1; else d.r[from - BINS] = 1;
			d.lo = from < BINS ? from : BINS - 1;
			memset(y, 0, L * 4);
			move(&p->n.t[0], &d, &in, y, &a[i * L + from], &s[i * L + from]);
			y[BINS] = a[i * L + from] - s[i * L + from];
		}
	});
}

void pop_step(Pop *p) {
	const Net *n = &p->n;
	int t = ++p->t, W = p->W;
	size_t G = (size_t)W * p->H;
	for (int a = 0; a < n->na; a++) spread(p, a);
	float *f0 = p->fired[0] + G * (t & (RING - 1)), *f1 = p->fired[1] + G * (t & (RING - 1));
	APPLY(p->H, {
		for (int x = 0; x < W; x++) {
			size_t g = (size_t)i * W + x;
			if (p->rom) { rom_update(p, g, i, x, &f0[g], &f1[g]); continue; }
			float l[2] = {1e-9f, 1e-9f}, w[2] = {0}, v[2] = {0};
			for (int a = 0; a < n->na; a++) {
				int s = n->t[n->a[a].src].inh;
				l[s] += p->in[a][g]; w[s] += p->in[a][g] * p->wm[a]; v[s] += p->in[a][g] * p->wv[a];
			}
			float uneven = sqrtf(w[0] * w[0] / p->K[0] + w[1] * w[1] / p->K[1]) / DV;
			int tile = i * p->g / TH * (n->W / TW) + x * p->g / TW;
			float q = (float)(poke_rate(n, tile, t) / TS);
			f0[g] = f1[g] = 0;
			for (int c = 0; c < CLASSES; c++) {
				Kernel in;
				kernel(&in, off[c] * uneven, l[0], w[0] / l[0], v[0] / l[0], l[1], w[1] / l[1], v[1] / l[1]);
				f0[g] += update(p, 0, g, c, &in, q);
				f1[g] += update(p, 1, g, c, &in, q);
			}
		}
	});
}

double pop_spikes(const Pop *p) {
	double s = 0;
	size_t G = (size_t)p->W * p->H;
	for (int k = 0; k < 2; k++) for (size_t i = 0; i < G; i++) s += p->fired[k][G * (p->t & (RING - 1)) + i];
	return s;
}

double pop_at(const Pop *p, int x, int y) {
	size_t G = (size_t)p->W * p->H, i = G * (p->t & (RING - 1)) + (size_t)y * p->W + x;
	return p->fired[0][i] + p->fired[1][i];
}

int64_t pop_bytes(const Pop *p) {
	int64_t G = (int64_t)p->W * p->H;
	return G * ((p->rom ? MODES * 4 : 2 * CLASSES * sizeof(Dens)) + 2 * RING * 4 + 4 + 4 * p->n.na);
}

void pop_free(Pop *p) {
	for (int k = 0; k < 2; k++) { free(p->d[k]); free(p->fired[k]); }
	for (int a = 0; a < p->n.na; a++) { free(p->in[a]); free(p->kx[a]); free(p->ky[a]); }
	free(p->tmp); free(p->c); free(p);
}
