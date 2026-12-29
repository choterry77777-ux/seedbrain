#pragma once
#include "cortex.h"

#ifndef MODES
#define MODES 8
#endif

typedef struct Pop Pop;
typedef struct Rom Rom; // table written by rom.py
Pop *pop_new(const Net *, int g); // g: side of a group in sites, dividing TH
void pop_use(Pop *, const Rom *); // both cell types must share threshold and leak
void pop_step(Pop *);
double pop_spikes(const Pop *);
double pop_at(const Pop *, int x, int y); // spikes of one group in the last tick
int64_t pop_bytes(const Pop *);
void pop_free(Pop *);
float *pop_axis(int g, int s, int off, int *first, int *count);
