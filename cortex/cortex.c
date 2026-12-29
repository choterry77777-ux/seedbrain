// The fast engines. They share tiles, neuron update and spike lists, so the only
// difference between "conv" and "stamp" is where a spike's synapses come from.
#include "cortex.h"
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <stdatomic.h>
#include <string.h>

typedef struct { int8_t *les; uint16_t x, y; int16_t d; uint8_t gap, type; } Spike;
typedef struct { Spike *p; int n, cap; } List;

typedef struct { // M axon shapes
	int c, stride, dense, most;
	uint8_t *w;           // dense: M * c rows of stride
	uint32_t *row;        // sparse: M * (c+1) starts
	int16_t *dx;
	int32_t *off;         // dy * SW + dx, so a whole shape is one flat run
	uint8_t *sw;
} Shape;

typedef struct { // conv: stored synapses entering one tile along one axon
	int x0, y0, w, h;     // sources that can reach the tile
	uint32_t *at;
	uint16_t *to;
	uint8_t *wt;
	int8_t *d;
} In;

struct Eng {
	Net n;
	int stored, t, tx, ty, nt, learned;
	int16_t *v, *d;
	uint8_t *ta;          // type << 6 | ticks since last spike
	int8_t *owed;
	int8_t **les;         // stamp: per-synapse changes, only for neurons that have any
	List *hist;           // nt * RING
	Shape sh[4];
	In *in;               // nt * na
	_Atomic int64_t spikes, events, lesb, reached;
	int count;
};

static Shape shape_new(const Net *n, int a) {
	const Axon *q = &n->a[a];
	Shape s = {.c = 2 * q->s + 1};
	s.stride = (s.c + 16 + 15) & ~15;
	s.dense = !q->hebb && q->fan * 20 > s.c * s.c;
	s.row = malloc((size_t)n->M * (s.c + 1) * 4);
	size_t cap = 0, k = 0;
	if (s.dense) s.w = calloc((size_t)n->M * s.c, s.stride);
	for (int m = 0; m < n->M; m++) {
		size_t first = k;
		for (int y = 0; y < s.c; y++) {
			s.row[m * (s.c + 1) + y] = k;
			for (int x = 0; x < s.c; x++) {
				int w = syn(n, a, m, x - q->s, y - q->s);
				if (!w) continue;
				if (s.dense) s.w[((size_t)m * s.c + y) * s.stride + x] = w;
				if (k == cap) {
					cap = cap * 2 + 4096;
					s.dx = realloc(s.dx, cap * 2); s.off = realloc(s.off, cap * 4); s.sw = realloc(s.sw, cap);
				}
				s.dx[k] = x - q->s; s.off[k] = (y - q->s) * SW + x - q->s; s.sw[k++] = w;
			}
		}
		s.row[m * (s.c + 1) + s.c] = k;
		if ((int)(k - first) > s.most) s.most = k - first;
	}
	return s;
}

static inline int imax(int a, int b) { return a > b ? a : b; }
static inline int imin(int a, int b) { return a < b ? a : b; }

static void in_build(Eng *e, int tile, int a) {
	const Net *n = &e->n;
	const Axon *q = &n->a[a];
	const Shape *s = &e->sh[a];
	In *in = &e->in[tile * n->na + a];
	int X = tile % e->tx * TW, Y = tile / e->tx * TH;
	in->x0 = imax(0, X - q->ox - q->s); in->y0 = imax(0, Y - q->oy - q->s);
	in->w = imax(0, imin(n->W, X + TW - q->ox + q->s) - in->x0);
	in->h = imax(0, imin(n->H, Y + TH - q->oy + q->s) - in->y0);
	in->at = malloc(((size_t)in->w * in->h + 1) * 4);
	for (int pass = 0; pass < 2; pass++) {
		uint32_t k = 0;
		for (int i = 0; i < in->w * in->h; i++) {
			in->at[i] = k;
			int x = in->x0 + i % in->w, y = in->y0 + i / in->w;
			if (type_at(n, x, y) != q->src) continue;
			const uint32_t *row = s->row + shape_at(n, a, x, y) * (s->c + 1);
			for (int r = 0; r < s->c; r++) {
				int ly = y + q->oy - q->s + r - Y;
				if (ly < 0 || ly >= TH) continue;
				for (uint32_t j = row[r]; j < row[r + 1]; j++) {
					int lx = x + q->ox + s->dx[j] - X;
					if (lx < 0 || lx >= TW) continue;
					if (pass) { in->to[k] = ly * SW + lx; in->wt[k] = s->sw[j]; }
					k++;
				}
			}
		}
		in->at[in->w * in->h] = k;
		if (!pass) {
			in->to = malloc(k * 2 + 2); in->wt = malloc(k + 1);
			if (q->hebb) in->d = calloc(k + 1, 1);
		}
	}
}

#define APPLY(count, ...) dispatch_apply(count, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i_) { int i = (int)i_; __VA_ARGS__ })

Eng *eng_new(const Net *n, int stored) {
	Eng *e = calloc(1, sizeof *e);
	e->n = *n; e->stored = stored;
	e->tx = n->W / TW; e->ty = n->H / TH; e->nt = e->tx * e->ty;
	size_t N = (size_t)e->nt * TS;
	e->v = calloc(N, 2); e->ta = malloc(N);
	int plastic = n->t[0].plastic || n->t[1].plastic, heb = 0;
	if (plastic) { e->d = calloc(N, 2); e->owed = calloc(N, 1); }
	e->hist = calloc((size_t)e->nt * RING, sizeof(List));
	for (int a = 0; a < n->na; a++) { e->sh[a] = shape_new(n, a); heb |= n->a[a].hebb; }
	if (heb && !stored) e->les = calloc(N, sizeof(int8_t *));
	APPLY(e->nt, {
		int X = i % e->tx * TW, Y = i / e->tx * TH;
		uint8_t *p = e->ta + (size_t)i * TS;
		for (int k = 0; k < TS; k++) p[k] = type_at(&e->n, X + k % TW, Y + k / TW) << 6 | AGE;
	});
	if (stored) {
		e->in = calloc((size_t)e->nt * n->na, sizeof(In));
		APPLY(e->nt * e->n.na, { in_build(e, i / e->n.na, i % e->n.na); });
	}
	return e;
}

static inline void add1(uint16_t *p, int w) { int v = *p + w; *p = v > 65535 ? 65535 : v; }

// Add one axon shape, clipped to the tile, to the tile's input.
static void stamp(const Eng *e, int a, const Spike *f, int cx, int cy, int m, uint16_t *S, const uint8_t *ta) {
	const Axon *q = &e->n.a[a];
	const Shape *s = &e->sh[a];
	int x0 = imax(0, cx - q->s), x1 = imin(TW - 1, cx + q->s), y0 = imax(0, cy - q->s), y1 = imin(TH - 1, cy + q->s);
	if (x0 > x1 || y0 > y1) return;
	const uint32_t *row = s->row + m * (s->c + 1) - (cy - q->s);
	int d = f->d;
	if (s->dense) {
		const uint8_t *w = s->w + ((size_t)m * s->c + y0 - (cy - q->s)) * s->stride + x0 - (cx - q->s);
		uint16_t *p = S + y0 * SW + x0;
		uint8x16_t up = vdupq_n_u8(d > 0 ? d : 0), dn = vdupq_n_u8(d < 0 ? -d : 0);
		for (int y = y0; y <= y1; y++, w += s->stride, p += SW)
			for (int x = 0; x <= x1 - x0; x += 16) {
				uint8x16_t b = vld1q_u8(w + x);
				if (d) b = vandq_u8(vqsubq_u8(vqaddq_u8(b, up), dn), vtstq_u8(b, b));
				vst1q_u16(p + x, vqaddq_u16(vld1q_u16(p + x), vmovl_u8(vget_low_u8(b))));
				vst1q_u16(p + x + 8, vqaddq_u16(vld1q_u16(p + x + 8), vmovl_high_u8(b)));
			}
		return;
	}
	if (q->hebb) {
		for (int y = y0; y <= y1; y++) {
			uint16_t *p = S + y * SW + cx;
			const uint8_t *g = ta + y * TW + cx;
			int8_t *l = f->les - s->row[m * (s->c + 1)];
			for (uint32_t j = row[y], k = row[y + 1]; j < k; j++) {
				int to = s->dx[j];
				if (cx + to < x0 || cx + to > x1) continue;
				l[j] = clampi(l[j] + hebb(q, g[to] & 63, f->gap), -127, 127);
				add1(p + to, clampi(s->sw[j] + d + l[j], 0, 255));
			}
		}
		return;
	}
	uint32_t j = row[y0], k = row[y1 + 1];
	uint16_t *p = S + cy * SW + cx;
	const int32_t *off = s->off;
	const uint8_t *w = s->sw;
	if (cx - q->s >= 0 && cx + q->s < TW) {
		if (d) for (; j < k; j++) add1(p + off[j], clampi(w[j] + d, 0, 255));
		else for (; j < k; j++) add1(p + off[j], w[j]);
	} else { // part of the shape lies in a neighbour: send that part to a dummy cell
		uint16_t sink = 0;
		const int16_t *dx = s->dx;
		for (; j < k; j++) add1((unsigned)(cx + dx[j]) < TW ? p + off[j] : &sink, d ? clampi(w[j] + d, 0, 255) : w[j]);
	}
}

static void stored(const Eng *e, const In *in, const Axon *q, const Spike *f, int sx, int sy, uint16_t *S, const uint8_t *ta) {
	int x = sx - in->x0, y = sy - in->y0;
	if (x < 0 || y < 0 || x >= in->w || y >= in->h) return;
	uint32_t j = in->at[y * in->w + x], k = in->at[y * in->w + x + 1];
	if (q->hebb) {
		for (; j < k; j++) {
			int to = in->to[j];
			in->d[j] = clampi(in->d[j] + hebb(q, ta[to / SW * TW + to % SW] & 63, f->gap), -127, 127);
			add1(S + to, clampi(in->wt[j] + f->d + in->d[j], 0, 255));
		}
	} else if (f->d) {
		for (; j < k; j++) add1(S + in->to[j], clampi(in->wt[j] + f->d, 0, 255));
	} else {
		for (; j < k; j++) add1(S + in->to[j], in->wt[j]);
	}
}

static void fire(Eng *e, int tile, int i, int age, List *out) {
	size_t g = (size_t)tile * TS + i;
	int type = e->ta[g] >> 6, d = 0;
	const Type *q = &e->n.t[type];
	if (q->plastic) {
		int o = e->owed[g];
		if (o) {
			e->d[g] = clampi(e->d[g] + (o > 0 ? q->a1 * o : -q->b1 * o), -255, 255);
			e->owed[g] = 0;
		}
		d = e->d[g];
	}
	int8_t *les = 0;
	if (e->les) {
		for (int a = 0; a < e->n.na; a++) if (e->n.a[a].hebb && e->n.a[a].src == type) {
			if (!e->les[g]) {
				e->les[g] = calloc(1, e->sh[a].most);
				atomic_fetch_add_explicit(&e->lesb, e->sh[a].most, memory_order_relaxed);
			}
			les = e->les[g];
		}
	}
	if (out->n == out->cap) out->p = realloc(out->p, (out->cap = out->cap * 2 + 16) * sizeof(Spike));
	out->p[out->n++] = (Spike){les, i % TW, i / TW, d, age + 1, type};
}

static void tile_step(Eng *e, int tile, int reward) {
	static _Thread_local uint16_t *buf;
	if (!buf) buf = calloc(2 * SW * TH, 2);
	uint16_t *E = buf, *I = buf + SW * TH;
	const Net *n = &e->n;
	int t = e->t, X = tile % e->tx * TW, Y = tile / e->tx * TH;
	uint8_t *ta = e->ta + (size_t)tile * TS;
	int16_t *v = e->v + (size_t)tile * TS;
	int64_t events = 0;

	for (int a = 0; a < n->na; a++) {
		const Axon *q = &n->a[a];
		uint16_t *S = n->t[q->src].inh ? I : E;
		int slot = (t - q->delay) & (RING - 1);
		int tx0 = imax(0, X - q->ox - q->s) / TW, tx1 = imin(n->W - 1, X + TW - 1 - q->ox + q->s);
		int ty0 = imax(0, Y - q->oy - q->s) / TH, ty1 = imin(n->H - 1, Y + TH - 1 - q->oy + q->s);
		if (tx1 < 0 || ty1 < 0) continue;
		for (int sy = ty0; sy <= ty1 / TH; sy++) for (int sx = tx0; sx <= tx1 / TW; sx++) {
			const List *l = &e->hist[(size_t)(sy * e->tx + sx) * RING + slot];
			for (int j = 0; j < l->n; j++) {
				const Spike *f = &l->p[j];
				if (f->type != q->src) continue;
				int gx = sx * TW + f->x, gy = sy * TH + f->y, cx = gx + q->ox - X, cy = gy + q->oy - Y;
				if (cx < -q->s || cy < -q->s || cx > TW - 1 + q->s || cy > TH - 1 + q->s) continue;
				if (e->stored) stored(e, &e->in[tile * n->na + a], q, f, gx, gy, S, ta);
				else stamp(e, a, f, cx, cy, shape_at(n, a, gx, gy), S, ta);
			}
		}
	}
	for (int i = pokes(n, tile, t); i-- > 0;) {
		int p = poke_at(n, tile, t, i);
		add1(E + p / TW * SW + p % TW, POKE);
	}
	if (e->count) {
		int64_t c = 0;
		for (int y = 0; y < TH; y++) for (int x = 0; x < TW; x++) c += (E[y * SW + x] | I[y * SW + x]) != 0;
		atomic_fetch_add(&e->reached, c);
	}

	List *out = &e->hist[(size_t)tile * RING + (t & (RING - 1))];
	out->n = 0;
	const uint8x16_t keep = {n->t[0].keep, n->t[1].keep}, thr = {n->t[0].thr / 64, n->t[1].thr / 64};
	const uint16x8_t top = vdupq_n_u16(32767), zero = vdupq_n_u16(0);
	const int16x8_t lo = vdupq_n_s16(VMIN);
	for (int y = 0; y < TH; y++) {
		uint16_t *pe = E + y * SW, *pi = I + y * SW;
		for (int x = 0; x < TW; x += 16) {
			int i = y * TW + x;
			uint8x16_t b = vld1q_u8(ta + i), type = vshrq_n_u8(b, 6), age = vandq_u8(b, vdupq_n_u8(63));
			uint8x16_t kp = vqtbl1q_u8(keep, type), th = vqtbl1q_u8(thr, type), rf = vcltq_u8(age, vdupq_n_u8(REFR));
			int16x8_t v0 = vld1q_s16(v + i), v1 = vld1q_s16(v + i + 8);
			v0 = vqdmulhq_s16(v0, vreinterpretq_s16_u16(vshll_n_u8(vget_low_u8(kp), 7)));
			v1 = vqdmulhq_s16(v1, vreinterpretq_s16_u16(vshll_n_u8(vget_high_u8(kp), 7)));
			v0 = vuqaddq_s16(v0, vld1q_u16(pe + x)); v1 = vuqaddq_s16(v1, vld1q_u16(pe + x + 8));
			v0 = vmaxq_s16(vqsubq_s16(v0, vreinterpretq_s16_u16(vminq_u16(vld1q_u16(pi + x), top))), lo);
			v1 = vmaxq_s16(vqsubq_s16(v1, vreinterpretq_s16_u16(vminq_u16(vld1q_u16(pi + x + 8), top))), lo);
			vst1q_u16(pe + x, zero); vst1q_u16(pe + x + 8, zero); vst1q_u16(pi + x, zero); vst1q_u16(pi + x + 8, zero);
			int8x16_t srf = vreinterpretq_s8_u8(rf);
			v0 = vbicq_s16(v0, vmovl_s8(vget_low_s8(srf))); v1 = vbicq_s16(v1, vmovl_high_s8(srf));
			uint16x8_t f0 = vcgeq_s16(v0, vreinterpretq_s16_u16(vshll_n_u8(vget_low_u8(th), 6)));
			uint16x8_t f1 = vcgeq_s16(v1, vreinterpretq_s16_u16(vshll_n_u8(vget_high_u8(th), 6)));
			uint8x16_t f = vcombine_u8(vmovn_u16(f0), vmovn_u16(f1));
			vst1q_s16(v + i, vbicq_s16(v0, vreinterpretq_s16_u16(f0)));
			vst1q_s16(v + i + 8, vbicq_s16(v1, vreinterpretq_s16_u16(f1)));
			uint8x16_t na = vbicq_u8(vminq_u8(vaddq_u8(age, vdupq_n_u8(1)), vdupq_n_u8(AGE)), f);
			vst1q_u8(ta + i, vorrq_u8(na, vshlq_n_u8(type, 6)));
			if (vmaxvq_u8(f)) {
				uint8_t ff[16], ag[16];
				vst1q_u8(ff, f); vst1q_u8(ag, age);
				for (int k = 0; k < 16; k++) if (ff[k]) fire(e, tile, i + k, ag[k], out);
			}
		}
	}
	if (reward && e->owed) {
		int8_t *o = e->owed + (size_t)tile * TS;
		for (int i = 0; i < TS; i++)
			if ((ta[i] & 63) <= WIN && n->t[ta[i] >> 6].plastic) o[i] = clampi(o[i] + reward, -4, 4);
	}
	for (int j = 0; j < out->n; j++) for (int a = 0; a < n->na; a++) if (n->a[a].src == out->p[j].type) events += n->a[a].fan;
	atomic_fetch_add_explicit(&e->spikes, out->n, memory_order_relaxed);
	atomic_fetch_add_explicit(&e->events, events, memory_order_relaxed);
}

static void fade_bytes(int8_t *p, size_t n, int f, int *left) {
	int any = 0;
	for (size_t i = 0; i < n; i++) { p[i] = fade1(p[i], f); any |= p[i]; }
	*left = any;
}

static void tile_fade(Eng *e, int tile) {
	const Net *n = &e->n;
	size_t g = (size_t)tile * TS;
	if (e->d && e->learned)
		for (int i = 0; i < TS; i++) e->d[g + i] = fade1(e->d[g + i], n->t[e->ta[g + i] >> 6].forget);
	for (int a = 0; a < n->na; a++) {
		if (!n->a[a].hebb) continue;
		int f = n->t[n->a[a].src].forget, left;
		if (e->stored) {
			In *in = &e->in[tile * n->na + a];
			if (f) fade_bytes(in->d, in->at[in->w * in->h], f, &left);
		} else for (int i = 0; i < TS; i++) if (e->les[g + i] && e->ta[g + i] >> 6 == n->a[a].src) {
			fade_bytes(e->les[g + i], e->sh[a].most, f, &left);
			if (!left && (e->ta[g + i] & 63) >= RING) { // nothing learned and no spike in flight
				free(e->les[g + i]); e->les[g + i] = 0;
				atomic_fetch_sub_explicit(&e->lesb, e->sh[a].most, memory_order_relaxed);
			}
		}
	}
}

void eng_step(Eng *e, int reward) {
	e->t++;
	e->spikes = e->events = 0;
	if (e->t % EPOCH == 0) APPLY(e->nt, { tile_fade(e, i); });
	APPLY(e->nt, { tile_step(e, i, reward); });
	if (reward) e->learned = 1;
}

double eng_reached(Eng *e) {
	e->count = 1; e->reached = 0;
	eng_step(e, 0);
	e->count = 0;
	return (double)e->reached / ((double)e->nt * TS);
}

Stats eng_stats(Eng *e) {
	size_t N = (size_t)e->nt * TS;
	int64_t b = N * 3 + (e->d ? N * 3 : 0) + (e->les ? N * 8 : 0) + e->lesb;
	for (size_t i = 0; i < (size_t)e->nt * RING; i++) b += sizeof(List) + e->hist[i].cap * sizeof(Spike);
	for (int a = 0; a < e->n.na; a++) {
		const Shape *s = &e->sh[a];
		size_t k = s->row[(size_t)e->n.M * (s->c + 1) - 1];
		if (!e->stored) b += (s->dense ? (int64_t)e->n.M * s->c * s->stride : 0) + k * 7 + (int64_t)e->n.M * (s->c + 1) * 4;
		else for (int i = 0; i < e->nt; i++) {
			const In *in = &e->in[i * e->n.na + a];
			b += ((int64_t)in->w * in->h + 1) * 4 + (int64_t)in->at[in->w * in->h] * (in->d ? 4 : 3);
		}
	}
	return (Stats){e->spikes, e->events, b};
}

uint64_t eng_digest(Eng *e) {
	const Net *n = &e->n;
	uint64_t h = 0;
	for (int tile = 0; tile < e->nt; tile++) {
		int X = tile % e->tx * TW, Y = tile / e->tx * TH;
		for (int i = 0; i < TS; i++) {
			size_t g = (size_t)tile * TS + i;
			int x = X + i % TW, y = Y + i / TW;
			h += dig_neuron(x, y, e->v[g], e->ta[g] & 63, e->owed ? e->owed[g] : 0, e->d ? e->d[g] : 0);
			if (e->les && e->les[g]) for (int a = 0; a < n->na; a++) if (n->a[a].hebb && n->a[a].src == e->ta[g] >> 6) {
				const Shape *s = &e->sh[a];
				const uint32_t *row = s->row + shape_at(n, a, x, y) * (s->c + 1);
				for (int r = 0; r < s->c; r++) for (uint32_t j = row[r]; j < row[r + 1]; j++) {
					int d = e->les[g][j - row[0]];
					if (d) h += dig_syn(x, y, a, s->dx[j], r - n->a[a].s, d);
				}
			}
		}
		if (e->stored) for (int a = 0; a < n->na; a++) {
			const In *in = &e->in[tile * n->na + a];
			if (in->d) for (int i = 0; i < in->w * in->h; i++) for (uint32_t j = in->at[i]; j < in->at[i + 1]; j++) if (in->d[j]) {
				int sx = in->x0 + i % in->w, sy = in->y0 + i / in->w;
				h += dig_syn(sx, sy, a, X + in->to[j] % SW - sx - n->a[a].ox, Y + in->to[j] / SW - sy - n->a[a].oy, in->d[j]);
			}
		}
	}
	return h;
}

void eng_spiked(Eng *e, void (*f)(void *, int, int), void *u) {
	for (int i = 0; i < e->nt; i++) {
		const List *l = &e->hist[(size_t)i * RING + (e->t & (RING - 1))];
		for (int j = 0; j < l->n; j++) f(u, i % e->tx * TW + l->p[j].x, i / e->tx * TH + l->p[j].y);
	}
}

void eng_free(Eng *e) {
	for (size_t i = 0; i < (size_t)e->nt * RING; i++) free(e->hist[i].p);
	if (e->les) for (size_t i = 0; i < (size_t)e->nt * TS; i++) free(e->les[i]);
	if (e->in) for (int i = 0; i < e->nt * e->n.na; i++) { free(e->in[i].at); free(e->in[i].to); free(e->in[i].wt); free(e->in[i].d); }
	for (int a = 0; a < e->n.na; a++) { free(e->sh[a].w); free(e->sh[a].row); free(e->sh[a].dx); free(e->sh[a].off); free(e->sh[a].sw); }
	free(e->v); free(e->d); free(e->ta); free(e->owed); free(e->les); free(e->hist); free(e->in); free(e);
}
