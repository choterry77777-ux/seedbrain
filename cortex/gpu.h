#pragma once
#include "pop.h"

typedef struct Gpu Gpu;
Gpu *gpu_new(const Net *, int g, const void *rom);
void gpu_step(Gpu *, int ticks);
double gpu_spikes(const Gpu *);
double gpu_at(const Gpu *, int x, int y);
int64_t gpu_bytes(const Gpu *);
const char *gpu_name(const Gpu *);
void gpu_free(Gpu *);
