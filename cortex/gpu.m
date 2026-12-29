// The compressed group engine on the Mac's GPU: one thread per group, many ticks
// per submission. Same rules and tables as pop.c (tables in half precision), but chance
// is drawn once per cell type, not once per cause, so runs agree on average, not exactly.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "gpu.h"
#include <math.h>

typedef struct { int src, inh, delay, lx, ly, nx, ny; float per, kx[16], ky[16]; } GAxon;
typedef struct { int W, H, na, g, tx, side, lit; uint32_t seed; float N[2], umax[2]; GAxon a[4]; } GNet;
typedef struct { uint32_t t; float q; float still[MODES * MODES]; } GTick;

static NSString *source = @"\n"
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct Axon { int src, inh, delay, lx, ly, nx, ny; float per, kx[16], ky[16]; };\n"
"struct Net { int W, H, na, g, tx, side, lit; uint seed; float N[2], umax[2]; Axon a[4]; };\n"
"struct Tick { uint t; float q; packed_float4 still[M * Q]; };\n"
"static uint h32(uint a, uint b, uint c) {\n"
"  ulong x = (ulong(a) << 32 | b) * 0x9e3779b97f4a7c15ul ^ ulong(c) * 0xd6e8feb86659fd93ul;\n"
"  x ^= x >> 32; x *= 0xd6e8feb86659fd93ul; x ^= x >> 29; x *= 0xbf58476d1ce4e5b9ul;\n"
"  return uint(x ^ x >> 32);\n"
"}\n"
// spikes with this mean and variance; r is a normal and u a uniform random number
"static float draw(float mean, float var, float most, float r, float u) {\n"
"  float k = 0;\n"
"  if (mean > 12) k = floor(mean + sqrt(var) * r + u);\n"
"  else if (var < .01f * mean) k = floor(mean + u);\n"
"  else { float q = exp(-mean), s = q; while (u > s && k < 60) { k++; q *= mean / k; s += q; } }\n"
"  return clamp(k, 0.f, most);\n"
"}\n"
"kernel void tick(constant Net &n [[buffer(0)]], constant Tick &now [[buffer(1)]], constant float *head [[buffer(2)]],\n"
"    device const half4 *cell [[buffer(3)]], device packed_float4 *state [[buffer(4)]],\n"
"    device ushort *fired [[buffer(5)]], uint2 at [[thread_position_in_grid]]) {\n"
"  const int G = n.W * n.H, g = at.y * n.W + at.x;\n"
"  float l[2] = {0, 0};\n"
"  for (int a = 0; a < n.na; a++) {\n"
"    constant Axon &x = n.a[a];\n"
"    device const ushort *f = fired + ulong(x.src * 16 + ((now.t - x.delay) & 15)) * G;\n"
"    float s = 0;\n"
"    for (int j = 0; j < x.ny; j++) {\n"
"      int y = int(at.y) - x.ly - j;\n"
"      if (y < 0 || y >= n.H) continue;\n"
"      float row = 0;\n"
"      for (int i = 0; i < x.nx; i++) { int u = int(at.x) - x.lx - i; if (u >= 0 && u < n.W) row += x.kx[i] * f[y * n.W + u]; }\n"
"      s += x.ky[j] * row;\n"
"    }\n"
"    l[x.inh] += s * x.per;\n"
"  }\n"
"  float ue = min(sqrt(l[0]) / n.umax[0], .9999f) * (n.side - 1), ui = min(sqrt(l[1]) / n.umax[1], .9999f) * (n.side - 1);\n"
"  int e = int(ue), i = int(ui);\n"
"  float x = ue - e, y = ui - i;\n"
"  bool far = x + y > 1;\n" // blend the three corners of the triangle the point is in
"  half3 w = far ? half3(x + y - 1, 1 - y, 1 - x) : half3(1 - x - y, x, y);\n"
"  int3 c4 = int3((e + far) * n.side + i + far, (e + 1) * n.side + i, e * n.side + i + 1) * ((M + 1) * Q);\n"
"  float4 c[Q]; for (int k = 0; k < Q; k++) c[k] = state[g * Q + k];\n"
"  float out[M + 1];\n"
"  constant float *awk = head + 2 * M;\n"
"  for (int j = 0; j <= M; j++) {\n"
"    float s = 0;\n"
"    for (int k = 0; k < Q; k++) {\n"
"      int o = j * Q + k;\n"
"      half4 m = w.x * cell[c4.x + o] + w.y * cell[c4.y + o] + w.z * cell[c4.z + o];\n"
"      s += dot(float4(m), c[k]);\n"
"    }\n"
"    out[j] = s;\n"
"  }\n"
"  float awake = 0;\n"
"  for (int k = 0; k < Q; k++) awake += dot(float4(awk[k * 4], awk[k * 4 + 1], awk[k * 4 + 2], awk[k * 4 + 3]), c[k]);\n"
"  awake = clamp(awake, 0.f, 1.f);\n"
"  float stay = awake - clamp(out[M], 0.f, awake), q = now.q, all = 0;\n"
"  int tile = int(at.y) * n.g / 128 * n.tx + int(at.x) * n.g / 256;\n"
"  if (n.lit && tile >= n.lit) q = 0;\n"
"  uint h = h32(g, now.t, n.seed + 900), h2 = h32(g, now.t, n.seed + 901);\n"
"  float rad = sqrt(-2 * log((float(h & 0xffffff) + 1.f) / 16777217.f)), ang = 6.2831853f * (float(h2 & 0xffffff) / 16777216.f);\n"
"  float2 r = rad * float2(cos(ang), sin(ang)), u = float2(h >> 16 ^ h2 >> 24, (h2 >> 8 ^ h) & 0xffff) / 65536.f;\n"
"  float dealt = min(n.g * n.g / 32768.f, 1.f);\n" // share of a tile's outside drive one group gets
"  for (int k = 0; k < 2; k++) {\n"
"    float N = n.N[k], self = (awake - stay) * (1 - q) * N, pushed = awake * q * N, own = N / (n.N[0] + n.N[1]);\n"
"    float s = draw(self + pushed, self * (stay / max(awake, 1e-6f)) + pushed * (1 - dealt * own), awake * N, r[k], u[k]);\n"
"    s = min(s, floor(awake * N));\n"
"    fired[ulong(k * 16 + (now.t & 15)) * G + g] = ushort(min(s, 65535.f));\n"
"    all += s;\n"
"  }\n"
"  all /= n.N[0] + n.N[1];\n"
"  float luck = all - ((awake - stay) * (1 - q) + awake * q);\n"
"  constant packed_float4 *force = (constant packed_float4 *)(head + 3 * M);\n"
"  for (int j = 0; j < M; j++) {\n"
"    float s = 0;\n"
"    for (int k = 0; k < Q; k++) s += dot(float4(now.still[j * Q + k]), c[k]);\n"
"    if (n.lit) for (int k = 0; k < Q; k++) s += (q - now.q) * dot(float4(force[j * Q + k]), c[k]);\n"
"    out[j] = (s + (1 - q) * out[j]) * (1 - luck) + luck * head[M + j];\n"
"  }\n"
"  for (int k = 0; k < Q; k++) state[g * Q + k] = float4(out[k * 4], out[k * 4 + 1], out[k * 4 + 2], out[k * 4 + 3]);\n"
"}\n";

struct Gpu {
	Net n; GNet g; int t; size_t G;
	const float *head;
	float base[MODES * MODES], force[MODES * MODES]; // the step at the ordinary point, and what full drive adds
	void *dev, *queue, *pipe, *bhead, *bcell, *bstate, *bfired;
};
#define OBJ(type, p) ((__bridge type)(p))

Gpu *gpu_new(const Net *n, int g, const void *rom) {
	Gpu *p = calloc(1, sizeof *p);
	const int *top = rom;
	const float *f = (const float *)rom + 2;
	p->n = *n;
	p->G = (size_t)(n->W / g) * (n->H / g);
	p->g = (GNet){.W = n->W / g, .H = n->H / g, .na = n->na, .g = g, .tx = n->W / TW, .side = top[1], .lit = n->lit, .seed = n->seed, .umax = {f[0], f[1]}};
	for (int k = 0; k < 2; k++) p->g.N[k] = round(g * g * (k ? 256 - n->t[0].share : n->t[0].share) / 256.0);
	for (int a = 0; a < n->na; a++) {
		const Axon *q = &n->a[a];
		GAxon *x = &p->g.a[a];
		*x = (GAxon){.src = q->src, .inh = n->t[q->src].inh, .delay = q->delay, .per = (float)q->fan / (g * g)};
		float *kx = pop_axis(g, q->s, q->ox, &x->lx, &x->nx), *ky = pop_axis(g, q->s, q->oy, &x->ly, &x->ny);
		if (x->nx > 16 || x->ny > 16) { fprintf(stderr, "groups too small for the GPU engine\n"); exit(1); }
		memcpy(x->kx, kx, x->nx * 4); memcpy(x->ky, ky, x->ny * 4);
		free(kx); free(ky);
	}
	p->head = f + 2;
	size_t head = 3 * MODES + 2 * MODES * MODES, cells = (size_t)top[1] * top[1] * (MODES + 1) * MODES;
	@autoreleasepool {
		NSError *err = nil;
		id<MTLDevice> d = MTLCreateSystemDefaultDevice();
		MTLCompileOptions *o = [MTLCompileOptions new];
		o.preprocessorMacros = @{@"M": @(MODES), @"Q": @(MODES / 4)};
		id<MTLLibrary> lib = [d newLibraryWithSource:source options:o error:&err];
		if (!lib) { NSLog(@"%@", err); exit(1); }
		id<MTLComputePipelineState> pipe = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"tick"] error:&err];
		if (!pipe) { NSLog(@"%@", err); exit(1); }
		id<MTLBuffer> st = [d newBufferWithLength:p->G * MODES * 4 options:MTLResourceStorageModeShared];
		for (size_t i = 0; i < p->G; i++) memcpy((float *)st.contents + i * MODES, p->head, MODES * 4);
		id<MTLBuffer> fi = [d newBufferWithLength:p->G * 2 * RING * 2 options:MTLResourceStorageModeShared];
		memset(fi.contents, 0, fi.length);
		id<MTLBuffer> cb = [d newBufferWithLength:cells * 2 options:MTLResourceStorageModeShared];
		// Half precision is too coarse for the matrices themselves, whose errors
		// would pile up tick after tick, but fine for how they differ from the one
		// for 1 excitatory and 1/4 inhibitory input per tick.
		int side = top[1], re = lround(1 / f[0] * (side - 1)), ri = lround(.5 / f[1] * (side - 1));
		const float *ref = p->head + head + (size_t)(re * side + ri) * (MODES + 1) * MODES;
		for (int k = 0; k < MODES * MODES; k++) {
			p->base[k] = p->head[3 * MODES + k] + ref[k];
			p->force[k] = p->head[3 * MODES + MODES * MODES + k] - ref[k];
		}
		// The last row becomes the share that fires: the share that stays is so
		// near 1 that half precision would round the firing away.
		for (size_t i = 0; i < cells; i++) {
			size_t at = i % ((MODES + 1) * MODES);
			float v = p->head[head + i];
			((__fp16 *)cb.contents)[i] = (__fp16)(at < MODES * MODES ? v - ref[at] : p->head[2 * MODES + at - MODES * MODES] - v);
		}
		float top3[3 * MODES + MODES * MODES];
		memcpy(top3, p->head, 3 * MODES * 4);
		memcpy(top3 + 3 * MODES, p->force, sizeof p->force);
		p->bhead = (__bridge_retained void *)[d newBufferWithBytes:top3 length:sizeof top3 options:MTLResourceStorageModeShared];
		p->bcell = (__bridge_retained void *)cb;
		p->bstate = (__bridge_retained void *)st; p->bfired = (__bridge_retained void *)fi;
		p->queue = (__bridge_retained void *)[d newCommandQueue];
		p->pipe = (__bridge_retained void *)pipe; p->dev = (__bridge_retained void *)d;
	}
	return p;
}

void gpu_step(Gpu *p, int ticks) {
	@autoreleasepool {
		id<MTLCommandBuffer> cb = [OBJ(id<MTLCommandQueue>, p->queue) commandBuffer];
		id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
		id<MTLComputePipelineState> pipe = OBJ(id<MTLComputePipelineState>, p->pipe);
		[en setComputePipelineState:pipe];
		[en setBytes:&p->g length:sizeof p->g atIndex:0];
		[en setBuffer:OBJ(id<MTLBuffer>, p->bhead) offset:0 atIndex:2];
		[en setBuffer:OBJ(id<MTLBuffer>, p->bcell) offset:0 atIndex:3];
		[en setBuffer:OBJ(id<MTLBuffer>, p->bstate) offset:0 atIndex:4];
		[en setBuffer:OBJ(id<MTLBuffer>, p->bfired) offset:0 atIndex:5];
		while (ticks-- > 0) {
			GTick now = {.t = ++p->t};
			now.q = poke_rate(&p->n, 0, p->t) / TS;
			for (int k = 0; k < MODES * MODES; k++) now.still[k] = p->base[k] + now.q * p->force[k];
			[en setBytes:&now length:sizeof now atIndex:1];
			[en dispatchThreads:MTLSizeMake(p->g.W, p->g.H, 1) threadsPerThreadgroup:MTLSizeMake(pipe.threadExecutionWidth, 4, 1)];
		}
		[en endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		if (cb.error) { NSLog(@"%@", cb.error); exit(1); }
	}
}

static const uint16_t *last(const Gpu *p, int k) {
	return (const uint16_t *)OBJ(id<MTLBuffer>, p->bfired).contents + (size_t)(k * RING + (p->t & (RING - 1))) * p->G;
}
double gpu_at(const Gpu *p, int x, int y) { size_t i = (size_t)y * p->g.W + x; return last(p, 0)[i] + last(p, 1)[i]; }
double gpu_spikes(const Gpu *p) {
	double s = 0;
	for (int k = 0; k < 2; k++) for (size_t i = 0; i < p->G; i++) s += last(p, k)[i];
	return s;
}
int64_t gpu_bytes(const Gpu *p) { return p->G * (MODES * 4 + 2 * RING * 2) + (int64_t)OBJ(id<MTLBuffer>, p->bcell).length; }
const char *gpu_name(const Gpu *p) { return OBJ(id<MTLDevice>, p->dev).name.UTF8String; }
void gpu_free(Gpu *p) {
	void *o[] = {p->bhead, p->bcell, p->bstate, p->bfired, p->pipe, p->queue, p->dev};
	for (int i = 0; i < 7; i++) CFRelease(o[i]);
	free(p);
}
