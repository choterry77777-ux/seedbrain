"""Compress the group engine to a few numbers per group.

A group's state is hundreds of voltage shares, but one tick is linear in them
once the input is known. So look for the few combinations that best carry past
input into future firing (balanced truncation, from sampled states and sampled
sensitivities), and tabulate the small matrices that step them.

usage: rom.py out_prefix synapses numbers...
The first number is the constant 1, which carries the average state.
"""
import ctypes as C
import sys

import numpy as np

lib = C.CDLL("./librom.dylib")
lib.bench_pop.restype = C.c_void_p
lib.bench_pop.argtypes = [C.c_int] * 4 + [C.c_double] + [C.c_int] * 3
F = np.ctypeslib.ndpointer(np.float32)
lib.pop_step.argtypes = lib.pop_free.argtypes = [C.c_void_p]
lib.pop_state.argtypes = [C.c_void_p, C.c_int, F, F, F]
lib.pop_matrix.argtypes = [C.c_void_p, C.c_float, C.c_float, F, F, F]

out, K, sizes = sys.argv[1], int(sys.argv[2]), [int(v) for v in sys.argv[3:]]
L, FIELD, SIDE, BACK = lib.pop_len(), 100, 96, 50
CL = 3 if L % 3 == 0 and L > 200 else 1  # classes
B = L // CL - 3                          # voltage bins
rng = np.random.default_rng(1)

# States and inputs met while running. None of these drives is used by popbench.
runs = []  # (inputs over time, states over time) of single groups
f1, f2, x = np.zeros(1, np.float32), np.zeros(1, np.float32), np.zeros(L, np.float32)
for hz, burst, lit in [(.3, 0, 0), (.8, 0, 0), (1.6, 0, 0), (3, 0, 0), (5, 0, 0), (.7, 150, 0), (1.2, 250, 0), (1.8, 170, 0), (5, 0, 12), (9, 0, 4)]:
    p = lib.bench_pop(1024, K, FIELD, 128, hz, burst, lit, 31)
    who = rng.choice(64, 6, replace=False)
    lam, st = np.zeros((6, 600, 2)), np.zeros((6, 600, L), np.float32)
    for t in range(600):
        lib.pop_step(p)
        for j, g in enumerate(who):
            lib.pop_state(p, int(g), x, f1, f2)
            lam[j, t], st[j, t] = (f1[0], f2[0]), x
    lib.pop_free(p)
    runs += list(zip(lam, st))
X = np.concatenate([s[5::4] for _, s in runs]).astype(np.float64)
umax = np.sqrt(np.max([l.max(0) for l, _ in runs], 0) * 1.5 + 1)

p = lib.bench_pop(1024, K, FIELD, 128, 1, 0, 0, 31)
Tm, am, sm = np.zeros((CL, B + 3, B + 3), np.float32), np.zeros(L, np.float32), np.zeros(L, np.float32)
part = np.repeat([2 / 3, 1 / 6, 1 / 6] if CL == 3 else [1], B + 3)


def matrix(e, i):
    """One tick of input e, i: next shares as T[class][from, to], and rows giving the awake and staying shares."""
    lib.pop_matrix(p, e, i, Tm, am, sm)
    return Tm, am * part, sm * part


shift, rest = np.zeros((L, L)), np.zeros(L)
start = np.zeros(L)
for o in range(B, L, B + 3):
    rest[o] = 1
    shift[o + 1, o] = shift[o + 2, o + 1] = 1
    start[o - 20] = 1  # voltage 0

# How firing at some moment depends on the state 0..BACK ticks before it.
sens = []
for l, _ in runs:
    rate = l.sum(1)
    for end in (int(rng.integers(BACK + 5, 600)), int(np.argmax(rate[BACK + 5:]) + BACK + 5)):
        z = None
        for t in range(end, end - BACK, -1):
            T, a, s = matrix(*l[t])
            if z is None:
                z = (a - s) / np.sqrt(.002 + l[t, 0] / K)
            else:
                z = np.einsum("cft,ct->cf", T, z.reshape(CL, -1)).ravel() + shift.T @ z
            sens.append(z)
Y = np.array(sens)

mean = X.mean(0)
D = X - mean
W, sv, Zt = np.linalg.svd(Y @ D[::3].T, full_matrices=False)
forced = np.zeros((L, L))  # everyone awake fires
for o in range(B, L, B + 3):
    forced[o, o - B:o] = forced[o, o + 2] = 1

grid = []
for a in range(SIDE):
    for b in range(SIDE):
        T, awake_row, stay_row = matrix(*(umax * [a, b] / (SIDE - 1)) ** 2)
        grid.append((T.copy(), stay_row))

for R in sizes:
    r = R - 1
    root = np.sqrt(sv[:r])
    U, V = D[::3].T @ Zt[:r].T / root, Y.T @ W[:, :r] / root
    print(f"{L} numbers -> {R}: lost {sv[r:].sum() / sv.sum() * 100:.3f}% of the link from state to firing; inputs up to {umax ** 2}")
    full = np.concatenate([mean[:, None], U], 1)  # state = full @ (1, c)
    by_class = full.reshape(CL, B + 3, R)

    def small(M, less=0.):
        """V-coordinates of M's output, with a first row that keeps the constant."""
        m = np.zeros((R, R))
        m[1:] = V.T @ M
        m[1:, 0] -= less * (V.T @ mean)
        return m

    cells = np.zeros((SIDE * SIDE, R + 1, R), np.float32)
    for k, (T, stay_row) in enumerate(grid):
        cells[k, :R] = small(np.einsum("cft,cfr->ctr", T, by_class).reshape(L, R))
        cells[k, 0, 0] = 1
        cells[k, R] = stay_row @ full
    force = small(forced @ full)
    force[0, 0] = 1
    with open(f"{out}{R}.bin", "wb") as f:
        np.array([R, SIDE], np.int32).tofile(f)
        for v in (umax, [1, *(V.T @ (start - mean))], [1, *(V.T @ (rest - mean))], awake_row @ full, small(shift @ full, 1), force, cells):
            np.asarray(v, np.float32).tofile(f)
