// Can a spiking brain learn to read digits from a reward signal?
//
// Eyes: 784 pixels that spike in proportion to brightness. Middle: H integrate-and-fire
// neurons, each wired to 12 nearby pixels by a hash of its number, so the wiring is
// never stored. Out: 10 neurons; the one driven hardest is the answer. Only the
// H x 10 synapses into the outputs learn.
//
//   clang -O3 -mcpu=native -ffast-math digits.c -lz -o digits && ./digits ../data/mnist
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

enum { TRAIN = 50000, VAL = 10000, TEST = 10000, N = TRAIN + VAL + TEST, HMAX = 16000, K = 12, T = 16, THR = 40, EPOCHS = 10 };

static uint32_t hash(uint32_t a, uint32_t b, uint32_t c) {
	uint64_t x = ((uint64_t)a << 32 | b) * 0x9e3779b97f4a7c15u ^ (uint64_t)c * 0xd6e8feb86659fd93u;
	x ^= x >> 32; x *= 0xd6e8feb86659fd93u; x ^= x >> 29; x *= 0xbf58476d1ce4e5b9u;
	return x ^ x >> 32;
}

static void load(const char *dir, const char *name, uint8_t *to, int skip, size_t len) {
	char path[512];
	snprintf(path, sizeof path, "%s/%s", dir, name);
	gzFile f = gzopen(path, "rb");
	if (!f || gzseek(f, skip, SEEK_SET) < 0 || gzread(f, to, len) != (int)len) { fprintf(stderr, "cannot read %s\n", path); exit(1); }
	gzclose(f);
}

static uint8_t *pix, label[N], *count; // count[image * HMAX + neuron]: spikes in T ticks
static float mean[HMAX];

static void see(int image, const int16_t (*src)[K]) {
	uint16_t train[784] = {0}; // bit t: the pixel spiked in tick t
	for (int p = 0; p < 784; p++) {
		int acc = hash(p, 0, 7) & 255;
		for (int t = 0; t < T; t++) { acc += pix[image * 784 + p]; if (acc >= 256) { acc -= 256; train[p] |= 1 << t; } }
	}
	for (int i = 0; i < HMAX; i++) {
		int v = 0, n = 0;
		for (int t = 0; t < T; t++) {
			v -= v >> 3;
			for (int k = 0; k < K; k++) v += (train[src[i][k]] >> t & 1) * (k < 8 ? 16 : -16); // 8 excite, 4 inhibit
			if (v >= THR) { v = 0; n++; }
		}
		count[(size_t)image * HMAX + i] = n;
	}
}

enum { ENGINE, REWARD, TEACHER };
typedef struct { int H, rule; float eta, val1, test1, val, test; } Job;

static int answer(const float *w, const float *x, int H, float *score) {
	int best = 0;
	for (int c = 0; c < 10; c++) {
		float s = 0;
		for (int i = 0; i < H; i++) s += w[c * H + i] * x[i];
		score[c] = s;
		if (s > score[best]) best = c;
	}
	return best;
}

static void features(int image, int H, float *x) {
	for (int i = 0; i < H; i++) x[i] = (count[(size_t)image * HMAX + i] - mean[i]) / T; // each neuron knows its usual rate
}

static float accuracy(const float *w, int H, int from, int len) {
	float *x = malloc(H * 4), score[10];
	int right = 0;
	for (int n = from; n < from + len; n++) { features(n, H, x); right += answer(w, x, H, score) == label[n]; }
	free(x);
	return 100.f * right / len;
}

static void learn(Job *j) {
	int H = j->H;
	float *w = calloc((size_t)10 * H, 4), *x = malloc(H * 4), score[10];
	if (j->rule == ENGINE) // start from random connections, or every answer would be a tie
		for (int i = 0; i < 10 * H; i++) w[i] = (hash(i, 1, 3) / 4294967296.f - .5f) * .02f;
	int *order = malloc(TRAIN * sizeof *order);
	for (int n = 0; n < TRAIN; n++) order[n] = n;
	uint32_t draws = 0;
	for (int e = 0; e < EPOCHS; e++) {
		for (int n = TRAIN - 1; n > 0; n--) { int m = hash(n, e, 11) % (n + 1), t = order[n]; order[n] = order[m]; order[m] = t; }
		for (int q = 0; q < TRAIN; q++) {
			int n = order[q], y = label[n];
			features(n, H, x);
			int c = answer(w, x, H, score);
			float size = 1e-3f;
			for (int i = 0; i < H; i++) size += x[i] * x[i];
			float step = j->eta / size;
			if (j->rule == TEACHER) { // told the right answer: every output learns
				for (int o = 0; o < 10; o++) {
					float d = step * ((o == y) - 1 / (1 + expf(-score[o])));
					for (int i = 0; i < H; i++) w[o * H + i] += d * x[i];
				}
				continue;
			}
			if (hash(++draws, 2, 5) % 10 == 0) c = hash(draws, 4, 9) % 10; // try something else now and then
			if (j->rule == REWARD) { // only "right" or "wrong", for the output that answered
				float d = step * ((c == y) - 1 / (1 + expf(-score[c])));
				for (int i = 0; i < H; i++) w[c * H + i] += d * x[i];
			} else { // the engine's rule: reward changes every axon of the neurons that just fired
				float d = step * ((c == y) ? 1 : -1) * .01f;
				for (int o = 0; o < 10; o++)
					for (int i = 0; i < H; i++) if (count[(size_t)n * HMAX + i]) w[o * H + i] += d;
			}
		}
		if (e == 0) { j->val1 = accuracy(w, H, TRAIN, VAL); j->test1 = accuracy(w, H, TRAIN + VAL, TEST); }
	}
	j->val = accuracy(w, H, TRAIN, VAL);
	j->test = accuracy(w, H, TRAIN + VAL, TEST);
	free(w); free(x); free(order);
}

int main(int argc, char **argv) {
	const char *dir = argc > 1 ? argv[1] : "data/mnist";
	pix = malloc((size_t)N * 784);
	count = malloc((size_t)N * HMAX);
	load(dir, "train-images-idx3-ubyte.gz", pix, 16, (size_t)60000 * 784);
	load(dir, "train-labels-idx1-ubyte.gz", label, 8, 60000);
	load(dir, "t10k-images-idx3-ubyte.gz", pix + (size_t)60000 * 784, 16, (size_t)TEST * 784);
	load(dir, "t10k-labels-idx1-ubyte.gz", label + 60000, 8, TEST);

	static int16_t src[HMAX][K];
	for (int i = 0; i < HMAX; i++) {
		int cx = 4 + hash(i, 0, 1) % 20, cy = 4 + hash(i, 1, 1) % 20;
		for (int k = 0; k < K; k++) src[i][k] = (cy - 4 + hash(i, k, 2) % 9) * 28 + cx - 4 + hash(i, k, 3) % 9;
	}
	dispatch_apply(N, DISPATCH_APPLY_AUTO, ^(size_t n) { see(n, src); });
	double firing = 0;
	for (int n = 0; n < TRAIN; n++)
		for (int i = 0; i < HMAX; i++) { mean[i] += (float)count[(size_t)n * HMAX + i] / TRAIN; firing += count[(size_t)n * HMAX + i] > 0; }
	printf("middle neurons that fire for a digit: %.1f%%\n", firing / TRAIN / HMAX * 100);

	static const int sizes[] = {800, 4000, 16000};
	static const float etas[] = {.5f, 2, 8};
	static Job jobs[27];
	int n = 0;
	for (int s = 0; s < 3; s++)
		for (int r = 0; r < 3; r++)
			for (int e = 0; e < 3; e++) jobs[n++] = (Job){.H = sizes[s], .rule = r, .eta = etas[e]};
	dispatch_apply(n, DISPATCH_APPLY_AUTO, ^(size_t i) { learn(&jobs[i]); });

	static const char *name[] = {"engine's own rule", "reward only", "told the answer"};
	for (int i = 0; i < n; i += 3) {
		Job *best = &jobs[i]; // step size chosen on images that neither training nor the test uses
		for (int e = 1; e < 3; e++) if (jobs[i + e].val > best->val) best = &jobs[i + e];
		printf("%6d learned numbers  %-18s 1 pass %5.1f%%   %d passes %5.1f%%   (step %g)\n", best->H * 10, name[best->rule], best->test1, EPOCHS, best->test, best->eta);
	}
}
