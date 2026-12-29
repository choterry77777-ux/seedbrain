// Large spiking sheets, three ways, all required to agree bit for bit:
//   ref   plain scalar code, wiring recomputed from its definition (tests only)
//   conv  the ordinary way: every synapse stored; compact, tiled, SIMD, all cores
//   stamp no synapse stored: a spike adds one of M shared axon shapes to the sheet
// One tick is 1 ms.
#pragma once
#include <stdint.h>
#include <stdlib.h>

enum {
	TW = 256, TH = 128, TS = TW * TH, // tile
	SW = TW + 32,                     // scratch row, with room for SIMD overrun
	RING = 16,                        // delays are 1..15 ticks
	WIN = 32, REFR = 2, EPOCH = 256, VMIN = -8000, AGE = 63
};

typedef struct {
	int inh, share;       // share of sites, of 256
	int thr, keep;        // threshold (multiple of 64), leak factor of 256
	int plastic, a1, b1;  // change per unit of reward / punishment
	int forget;           // per EPOCH
} Type;

typedef struct {
	int src;              // type this axon belongs to
	int ox, oy, s;        // where the field sits and its half width
	int fan, w, delay;    // expected synapses, mean weight, ticks
	int hebb, a0, b0;     // spike-timing learning per synapse (one such axon per type)
} Axon;

typedef struct {
	uint32_t seed;
	int W, H, na, M;      // sheet in sites (multiples of TW, TH), axons, shapes per axon
	Type t[2];
	Axon a[4];
	double hz;            // outside drive: forced spikes per neuron per second
	int burst;            // if set, drive comes only in the first tenth of every burst ticks, 10x as strong
	int lit;              // if set, only the first lit tiles are driven
} Net;

static inline uint32_t h32(uint32_t a, uint32_t b, uint32_t c) {
	uint64_t x = ((uint64_t)a << 32 | b) * 0x9e3779b97f4a7c15ull ^ (uint64_t)c * 0xd6e8feb86659fd93ull;
	x ^= x >> 32; x *= 0xd6e8feb86659fd93ull;
	x ^= x >> 29; x *= 0xbf58476d1ce4e5b9ull;
	return (uint32_t)(x ^ x >> 32);
}
static inline int type_at(const Net *n, int x, int y) { return (int)(h32(x, y, n->seed) & 255) >= n->t[0].share; }
static inline int shape_at(const Net *n, int a, int x, int y) { return h32(x, y, n->seed + 100 + a) % n->M; }

// Weight of the synapse at (dx,dy) from the field centre in shape m, 0 if none.
static inline int syn(const Net *n, int a, int m, int dx, int dy) {
	const Axon *q = &n->a[a];
	if (dx + q->ox == 0 && dy + q->oy == 0) return 0;
	double e = q->s + 1, k = (e - abs(dx)) * (e - abs(dy));
	uint32_t key = (uint32_t)(dy + 1024) << 12 | (uint32_t)(dx + 1024), salt = n->seed + 200 + a;
	if (h32(m, key, salt) >= q->fan * k / (e * e * e * e) * 4294967296.0) return 0;
	int w = q->w * (192 + (int)(h32(m, key, salt + 50) & 127)) >> 8;
	return w < 1 ? 1 : w > 255 ? 255 : w;
}

// Outside drive for one tile: how many forced spikes, and where the i-th lands.
static inline double poke_rate(const Net *n, int tile, int t) {
	double l = n->hz * TS / 1000;
	if (n->burst) l = t % n->burst < n->burst / 10 ? l * 10 : 0;
	return n->lit && tile >= n->lit ? 0 : l;
}
static inline int pokes(const Net *n, int tile, int t) {
	double l = poke_rate(n, tile, t);
	return (int)l + (h32(tile, t, n->seed + 1) < (l - (int)l) * 4294967296.0);
}
static inline int poke_at(const Net *n, int tile, int t, int i) { return h32(h32(tile, t, n->seed + 2), i, 7) % TS; }
#define POKE 30000

static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }
static inline int fade1(int d, int f) { return d > f ? d - f : d < -f ? d + f : 0; }

// Spike-timing change for a spike arriving now. age: ticks since the target
// fired, as stored; gap: ticks since the previous arrival on this synapse.
static inline int hebb(const Axon *q, int age, int gap) {
	if (age + 1 > WIN) return 0;
	return gap <= WIN && age + 1 < gap ? q->a0 : q->b0;
}

typedef struct { int64_t spikes, events, bytes; } Stats;
typedef struct Eng Eng;
Eng *eng_new(const Net *, int stored);
void eng_step(Eng *, int reward);
Stats eng_stats(Eng *); // spikes and synapse events of the last tick, bytes held
uint64_t eng_digest(Eng *);
double eng_reached(Eng *); // share of neurons receiving input in one more tick
void eng_free(Eng *);
void eng_spiked(Eng *, void (*f)(void *, int x, int y), void *);

typedef struct Ref Ref;
Ref *ref_new(const Net *);
void ref_step(Ref *, int reward);
uint64_t ref_digest(Ref *);
int64_t ref_spikes(Ref *);
int64_t ref_changed(Ref *);
void ref_free(Ref *);

static inline uint64_t dig(uint64_t a, uint64_t b) {
	a = (a ^ b * 0x9e3779b97f4a7c15ull) * 0xbf58476d1ce4e5b9ull;
	a ^= a >> 31; a *= 0x94d049bb133111ebull;
	return a ^ a >> 29;
}
static inline uint64_t dig_neuron(int x, int y, int v, int age, int owed, int d) {
	return dig(dig((uint64_t)y << 32 | (uint32_t)x, 3), (uint64_t)(uint16_t)v << 32 | (uint64_t)age << 24 | (uint64_t)(uint8_t)owed << 16 | (uint16_t)d);
}
static inline uint64_t dig_syn(int x, int y, int a, int dx, int dy, int d) {
	return dig(dig((uint64_t)y << 32 | (uint32_t)x, 11 + a), (uint64_t)(uint16_t)dx << 32 | (uint64_t)(uint16_t)dy << 16 | (uint8_t)d);
}
