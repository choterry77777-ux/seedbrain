"""SeedBrain's two ideas in a language model, against an ordinary transformer at the
same model size in bytes.

    dense   ordinary transformer, every weight stored
    seed    4x as many weights made from a seed; only a seed-chosen subset learns and is stored
    zero    the same, but the weights that never learn are 0 (is the seed doing anything?)
    keep    4x, learns everything for half the run, then stores only what changed most
    mem     lazy synapse memory alone (mem.c)
    hybrid  a half-size transformer, plus a memory that stores only its surprises

    python3 corpus.py && python3 seed.py sweep results.jsonl    # accuracy, all seeds and sizes
    python3 seed.py bench results.jsonl                         # time and memory, one at a time
    python3 seed.py report results.jsonl
"""
import os

os.environ["VECLIB_MAXIMUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import ctypes as C
import json
import resource
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
L, LAYERS, BATCH = 64, 2, 16
STEPS = int(os.environ.get("STEPS", 3000))
WORKERS = int(os.environ.get("WORKERS", 4))  # the matrix unit is shared, so more did not go faster
SIZES = ["~30K", "~120K", "~520K"]        # numbers stored by the ordinary transformer
DENSE = [(32, 1), (70, 2), (144, 4)]      # width, heads
BIG = [(70, 2), (144, 4), (288, 8)]       # about 4x the weights
HALF = [(22, 1), (48, 2), (99, 3)]        # about half


def softmax(z):
    p = np.exp(z - z.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return p


def flat(a):
    return a.reshape(-1, a.shape[-1])


def load(corpus):
    raw = np.frombuffer(open(f"{HERE}/../data/text/{corpus}.txt", "rb").read(), np.uint8)
    kinds, ids = np.unique(raw, return_inverse=True)
    ids = ids.astype(np.uint8)
    train, val, test = np.split(ids, [int(len(ids) * .85), int(len(ids) * .9)])
    return train, val, test, len(kinds)


# ---------------------------------------------------------------- transformer

def init(V, d, seed, kind=np.float32):
    """Every weight as the seed gives it, and which of them are the big matrices."""
    rng = np.random.default_rng(seed)
    a = d ** -.5
    n = lambda k, *s: (rng.standard_normal(s) * k).astype(kind)
    o, z = lambda m: np.ones(m, kind), lambda m: np.zeros(m, kind)
    w, big = [n(a, V, d), n(a, L, d)], []  # characters (also the output), positions
    for _ in range(LAYERS):
        at = len(w)
        w += [o(d), z(d), n(a, d, 3 * d), n(a / 2, d, d), o(d), z(d), n(a, d, 4 * d), z(4 * d), n(a / 4, 4 * d, d), z(d)]
        big += [at + 2, at + 3, at + 6, at + 8]
    return w + [o(d), z(d), z(V)], big


def norm(x, g, b):
    mu = x.mean(-1, keepdims=True)
    r = 1 / np.sqrt(((x - mu) ** 2).mean(-1, keepdims=True) + 1e-5)
    xh = (x - mu) * r
    return xh * g + b, (xh, r)


def unnorm(dy, g, kept):
    """Gradients of norm: for g, for b, and for its input."""
    xh, r = kept
    dx = dy * g
    dg, db = (dy * xh).sum((0, 1)), dy.sum((0, 1))
    return dg, db, r * (dx - dx.mean(-1, keepdims=True) - xh * (dx * xh).mean(-1, keepdims=True))


def forward(w, x, nh):
    E, P = w[0], w[1]
    B, n = x.shape
    d = E.shape[1]
    dh = d // nh
    h = E[x] + P[:n]
    mask = np.triu(np.full((n, n), -1e9, h.dtype), 1)
    kept = []
    for l in range(LAYERS):
        g1, b1, Wqkv, Wo, g2, b2, F1, c1, F2, c2 = w[2 + 10 * l:12 + 10 * l]
        a, n1 = norm(h, g1, b1)
        q, k, v = (a @ Wqkv).reshape(B, n, 3, nh, dh).transpose(2, 0, 3, 1, 4)
        A = softmax(q @ k.swapaxes(2, 3) / dh ** .5 + mask)
        o = (A @ v).swapaxes(1, 2).reshape(B, n, d)
        h1 = h + o @ Wo
        m, n2 = norm(h1, g2, b2)
        r = np.maximum(m @ F1 + c1, 0)
        kept.append((a, n1, q, k, v, A, o, m, n2, r))
        h = h1 + r @ F2 + c2
    gf, bf, c = w[-3:]
    y, nf = norm(h, gf, bf)
    return y @ E.T + c, (y, nf, kept)


def grads(w, x, y, nh):
    out, (top, nf, kept) = forward(w, x, nh)
    B, n = x.shape
    E = w[0]
    d = E.shape[1]
    dh = d // nh
    err = softmax(out)
    err[np.arange(B)[:, None], np.arange(n), y] -= 1
    err /= y.size
    g = [None] * len(w)
    gE = flat(err).T @ flat(top)
    g[-1] = err.sum((0, 1))
    g[-3], g[-2], down = unnorm(err @ E, w[-3], nf)
    for l in reversed(range(LAYERS)):
        at = 2 + 10 * l
        g1, b1, Wqkv, Wo, g2, b2, F1, c1, F2, c2 = w[at:at + 10]
        a, n1, q, k, v, A, o, m, n2, r = kept[l]
        g[at + 8], g[at + 9] = flat(r).T @ flat(down), down.sum((0, 1))
        dr = (down @ F2.T) * (r > 0)
        g[at + 6], g[at + 7] = flat(m).T @ flat(dr), dr.sum((0, 1))
        g[at + 4], g[at + 5], back = unnorm(dr @ F1.T, g2, n2)
        dh1 = down + back
        g[at + 3] = flat(o).T @ flat(dh1)
        do = (dh1 @ Wo.T).reshape(B, n, nh, dh).swapaxes(1, 2)
        dv, dA = A.swapaxes(2, 3) @ do, do @ v.swapaxes(2, 3)
        dA = A * (dA - (dA * A).sum(-1, keepdims=True)) / dh ** .5
        dq, dk = dA @ k, dA.swapaxes(2, 3) @ q
        dqkv = np.stack([dq, dk, dv]).transpose(1, 3, 0, 2, 4).reshape(B, n, 3 * d)
        g[at + 2] = flat(a).T @ flat(dqkv)
        g[at], g[at + 1], back = unnorm(dqkv @ Wqkv.T, g1, n1)
        down = dh1 + back
    g[0] = gE + np.eye(len(E), dtype=down.dtype)[x.ravel()].T @ flat(down)
    g[1] = np.zeros_like(w[1])
    g[1][:n] = down.sum(0)
    return g


class Model:
    """A transformer whose big matrices are base + (stored values at chosen places)."""

    def __init__(self, kind, size, V, seed):
        d, self.nh = {"dense": DENSE, "seed": BIG, "zero": BIG, "keep": BIG, "half": HALF}[kind][size]
        self.kind = kind
        self.w, self.big = init(V, d, seed)
        small = sum(a.size for i, a in enumerate(self.w) if i not in self.big)
        n_big = sum(self.w[i].size for i in self.big)
        self.where, self.base = {}, {}
        if kind in ("dense", "half"):
            self.bytes = 4 * (small + n_big)
        else:
            dense_w, dense_big = init(V, DENSE[size][0], 0)
            budget = 4 * sum(a.size for a in dense_w)  # what the ordinary transformer stores
            if kind == "keep":  # values, plus one bit per big weight to say which
                self.k = (budget - 4 * small - n_big // 8) // 4
                for i in self.big:
                    self.base[i] = self.w[i].copy()
            else:  # the seed says which, so only values are stored
                self.k = budget // 4 - small
                chosen = np.random.default_rng(seed + 1000).permutation(n_big)[:self.k]
                chosen.sort()
                self._split(chosen)
                for i in self.big:
                    seeded = self.w[i]
                    self.base[i] = seeded.copy()
                    if kind == "zero":
                        self.base[i] = np.zeros_like(seeded)
                        self.base[i].flat[self.where[i]] = seeded.flat[self.where[i]]
            self.bytes = 4 * (small + self.k) + (n_big // 8 if kind == "keep" else 0)
        self.train = [np.zeros(len(self.where[i]), np.float32) if i in self.where else self.w[i] for i in range(len(self.w))]
        self.m, self.v, self.t = [0 * a for a in self.train], [0 * a for a in self.train], 0
        self._materialize()

    def _split(self, chosen):
        start = 0
        for i in self.big:
            end = start + self.w[i].size
            self.where[i] = (chosen[(chosen >= start) & (chosen < end)] - start).astype(np.int32)
            start = end

    def _materialize(self):
        for i, at in self.where.items():
            np.copyto(self.w[i], self.base[i])
            self.w[i].ravel()[at] += self.train[i]

    def select(self):
        """keep: from now on only the k weights that moved furthest from the seed."""
        moved = np.concatenate([np.abs(self.w[i] - self.base[i]).ravel() for i in self.big])
        chosen = np.argpartition(moved, -self.k)[-self.k:]
        chosen.sort()
        self._split(chosen)
        for i, at in self.where.items():
            self.train[i] = (self.w[i] - self.base[i]).ravel()[at].copy()
            self.m[i], self.v[i] = self.m[i].ravel()[at].copy(), self.v[i].ravel()[at].copy()
        self._materialize()

    def step(self, x, y, lr):
        g = grads(self.w, x, y, self.nh)
        self.t += 1
        a = lr * (1 - .999 ** self.t) ** .5 / (1 - .9 ** self.t)
        for i, (p, m, v) in enumerate(zip(self.train, self.m, self.v)):
            gi = g[i].ravel()[self.where[i]] if i in self.where else g[i]
            m *= .9
            m += .1 * gi
            v *= .999
            v += .001 * gi * gi
            p -= a * m / (np.sqrt(v) + 1e-8)
        self._materialize()


def fit(model, train, lr, steps, seed):
    rng = np.random.default_rng(seed + 2000)
    warm = max(1, steps // 20)
    for t in range(steps):
        if model.kind == "keep" and t == steps // 2:
            model.select()
        i = rng.integers(0, len(train) - L - 1, BATCH)[:, None] + np.arange(L)
        shape = t / warm if t < warm else .1 + .45 * (1 + np.cos(np.pi * (t - warm) / (steps - warm)))
        model.step(train[i], train[i + 1], lr * min(1, shape))


def streams(model, data, step=16):  # the same batch as in training, so peak memory compares
    """Scores for data[33:], each made from at least the 32 characters before it."""
    starts = np.arange(0, len(data) - L, L // 2)
    for i in range(0, len(starts), step):
        at = starts[i:i + step][:, None] + np.arange(L)
        out, _ = forward(model.w, data[at], model.nh)
        yield L // 2 + 1 + int(starts[i]), out[:, L // 2:].reshape(-1, out.shape[-1])


def measure(model, data):
    right = bits = n = 0
    for first, z in streams(model, data):
        y = data[first:first + len(z)]
        p = softmax(z)
        right += (p.argmax(1) == y).sum()
        bits -= np.log2(p[np.arange(len(y)), y] + 1e-12).sum()
        n += len(y)
    return 100 * right / n, bits / n


# ---------------------------------------------------------------- lazy memory

_lib = None


def lib():
    global _lib
    if _lib is None:
        so = f"{HERE}/libmem.dylib"
        _lib = C.CDLL(so)
        _lib.mem_new.restype = C.c_void_p
        _lib.mem_new.argtypes = [C.c_uint64, C.c_uint64, C.c_int, C.c_float, C.c_float]
        _lib.mem_free.argtypes = [C.c_void_p]
        _lib.mem_run.argtypes = [C.c_void_p, C.c_void_p, C.c_long, C.c_long, C.c_void_p, C.c_int,
                                 C.POINTER(C.c_double), C.POINTER(C.c_long)]
    return _lib


class Memory:
    def __init__(self, nbytes, seed, V, eta, tau, model=None):
        self.m, self.model, self.bytes = lib().mem_new(int(nbytes), seed, V, eta, tau), model, int(nbytes)

    def run(self, data, learn, scores=None):
        """Over data[33:] (the same characters the transformer is scored on).
        scores: the transformer's, if already worked out."""
        bits, right, n = C.c_double(0), C.c_long(0), 0
        if self.model is None:
            n = (len(data) - L - 1) // (L // 2) * (L // 2) + L // 2
            lib().mem_run(self.m, data.ctypes.data, L // 2 + 1, n, None, learn, bits, right)
        else:
            for first, z in scores or streams(self.model, data):
                z = np.ascontiguousarray(z - z.max(1, keepdims=True), np.float32)
                lib().mem_run(self.m, data.ctypes.data, first, len(z), z.ctypes.data, learn, bits, right)
                n += len(z)
        return 100 * right.value / n, bits.value / n

    def free(self):
        lib().mem_free(self.m)


def best_memory(nbytes, seed, V, train, val, test, model=None, settings=((.1, .5), (.1, .95), (.4, .5), (.4, .95))):
    """Trained once on the training text for each setting; the validation text picks one."""
    # the transformer does not change here, so work its scores out once
    scores = [list((f, (z - z.max(1, keepdims=True)).astype(np.float16)) for f, z in streams(model, d)) if model else None
              for d in (train, val, test)]
    best = None
    for eta, tau in settings:
        mem = Memory(nbytes, seed, V, eta, tau, model)
        mem.run(train, 1, scores[0])
        vb = mem.run(val, 0, scores[1])[1]
        if best is None or vb < best["val_bits"]:
            acc, bits = mem.run(test, 0, scores[2])
            best = {"val_bits": vb, "acc": acc, "bits": bits, "eta": eta, "tau": tau}
        mem.free()
    return best


# ---------------------------------------------------------------- experiments

def run(job):
    kind, size, corpus, seed, lr, steps = (job[k] for k in ("kind", "size", "corpus", "seed", "lr", "steps"))
    train, val, test, V = load(corpus)
    dense_bytes = 4 * sum(a.size for a in init(V, DENSE[size][0], 0)[0])
    out = dict(job)
    how = base_kind(kind)
    if how == "mem":
        out.update(best_memory(dense_bytes, seed, V, train, val, test), bytes=dense_bytes)
    elif how == "hybrid":
        model = Model("half", size, V, seed)
        fit(model, train, lr, steps, seed)
        alone = measure(model, test)
        rest = dense_bytes - model.bytes
        out.update(best_memory(rest, seed, V, train, val, test, model), bytes=model.bytes + rest,
                   alone_acc=alone[0], alone_bits=alone[1])
    elif kind == "gate":  # does storing only surprises help, against storing always?
        out.update(best_memory(dense_bytes, seed, V, train, val, test, settings=((.1, 2), (.4, 2))), bytes=dense_bytes)
    else:
        model = Model(how, size, V, seed)
        fit(model, train, lr, steps, seed)
        out["val_bits"] = measure(model, val)[1]
        out["acc"], out["bits"] = measure(model, test)
        out["bytes"] = model.bytes
    return out


def base_kind(kind):
    """"long", "seed_long", ... are the same method trained three times as long."""
    return "dense" if kind == "long" else kind.removesuffix("_long")


def pool_run(jobs, path):
    key = lambda r: tuple(r.get(k) for k in ("phase", "kind", "size", "corpus", "seed", "lr", "steps"))  # timing rows lack some
    done = {key(r) for r in read(path)}  # so a stopped run can be continued
    jobs = [j for j in jobs if key(j) not in done]
    with Pool(WORKERS) as pool, open(path, "a") as f:
        for i, r in enumerate(pool.imap_unordered(run, jobs, chunksize=1)):
            f.write(json.dumps({k: (float(v) if isinstance(v, np.floating) else v) for k, v in r.items()}) + "\n")
            f.flush()
            print(f"{i + 1}/{len(jobs)} {r['phase']} {r['kind']} {SIZES[r['size']]} {r['corpus']} seed {r['seed']}: "
                  f"{r['acc']:.1f}% {r['bits']:.3f} bits", flush=True)


def read(path):
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


TRAINED = ("dense", "seed", "zero", "keep")


def sweep(path):
    subprocess.run(["clang", "-O3", "-mcpu=native", "-shared", "-o", f"{HERE}/libmem.dylib", f"{HERE}/mem.c"], check=True)
    # step size: one per method, chosen at the middle size on the validation text
    pool_run([{"phase": "tune", "kind": k, "size": 1, "corpus": "man", "seed": 0, "lr": lr, "steps": STEPS // 2}
              for k in TRAINED for lr in (.002, .005, .012, .03)], path)
    lrs = tuned(path)
    jobs = []
    for s in (0, 1, 2):  # small first, so there are results early
        for corpus in ("man", "go"):
            for seed in (1, 2, 3):
                if s == 2 and corpus == "go" and seed > 1:
                    continue  # the largest size is slow: three repeats on prose, one on code
                kinds = (*TRAINED, "mem", "hybrid", "gate") if s < 2 else ("dense", "seed", "keep", "mem", "hybrid")
                jobs += [{"phase": "main", "kind": k, "size": s, "corpus": corpus, "seed": seed,
                          "lr": lrs.get(k, lrs["dense"]), "steps": STEPS} for k in kinds]
            # all of these are under-trained at STEPS: one run each with three times as long
            jobs += [{"phase": "main", "kind": k, "size": s, "corpus": corpus, "seed": 1,
                      "lr": lrs.get(base_kind(k), lrs["dense"]), "steps": 3 * STEPS} for k in ("long", "seed_long", "hybrid_long")]
    pool_run(jobs, path)


def tuned(path):
    rows = sorted((r for r in read(path) if r["phase"] == "tune"), key=lambda r: -r["val_bits"])
    return {r["kind"]: r["lr"] for r in rows}  # the last one kept is the best


def one(kind, size, lr):
    """Time, speed and peak memory of one method, alone in its own process."""
    train, val, test, V = load("man")
    base_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    dense_bytes = 4 * sum(a.size for a in init(V, DENSE[size][0], 0)[0])
    model = mem = None
    seconds = 0.
    if kind != "mem":
        model = Model("half" if kind == "hybrid" else kind, size, V, 1)
        rng = np.random.default_rng(0)
        batch = lambda: (lambda i: (train[i], train[i + 1]))(rng.integers(0, len(train) - L - 1, BATCH)[:, None] + np.arange(L))
        per = []
        for phase in range(2):  # keep: before and after it drops what did not change
            if kind == "keep" and phase == 1:
                model.select()
            start = time.time()
            for _ in range(40):
                model.step(*batch(), lr)
            per.append((time.time() - start) / 40)
        seconds = STEPS * sum(per) / 2
    if kind in ("mem", "hybrid"):
        mem = Memory(dense_bytes - (model.bytes if model else 0), 1, V, .4, .95, model)
        start = time.time()
        mem.run(train, 1)
        seconds += time.time() - start
    text = [int(c) for c in test[:L]]
    start = time.time()
    for _ in range(200):  # one character at a time, as when writing
        window = np.array(text[-L:], np.uint8)
        z = forward(model.w, window[None], model.nh)[0][0, -1] if model else None
        if mem:
            now = np.append(window, np.uint8(0))
            bits, right = C.c_double(0), C.c_long(0)
            base = None if z is None else np.ascontiguousarray(z - z.max(), np.float32).ctypes.data
            lib().mem_run(mem.m, now.ctypes.data, L, 1, base, 0, bits, right)
            z = z if z is not None else np.zeros(V)
        text.append(int(np.argmax(z)))
    speed = 200 / (time.time() - start)
    print(json.dumps({"phase": "bench", "kind": kind, "size": size, "train_s": seconds, "chars_per_s": speed,
                      "peak_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, "base_mb": base_mb}))


def bench(path):
    lrs = tuned(path)
    with open(path, "a") as f:
        for size in (0, 1, 2):
            for kind in ("dense", "seed", "keep", "mem", "hybrid"):  # zero costs the same as seed
                for _ in range(3):
                    out = subprocess.run([sys.executable, __file__, "one", kind, str(size), str(lrs.get(kind, lrs.get("dense", .005)))],
                                         capture_output=True, text=True, check=True).stdout
                    f.write(out)
                    f.flush()
                print(out.strip(), flush=True)


def report(path):
    rows = read(path)
    mean = lambda v: (np.mean(v), np.std(v))
    names = dict(dense="ordinary transformer", long="  same, trained 3x longer", seed="seeded 4x, store changes",
                 seed_long="  same, trained 3x longer", zero="same, rest zero (no seed)", keep="4x, keep most-changed",
                 mem="lazy memory only", hybrid="half transformer + memory", hybrid_long="  same, trained 3x longer",
                 gate="memory, store always")
    lrs = tuned(path)
    for corpus in ("man", "go"):
        for s in range(3):
            print(f"\n== {corpus}, {SIZES[s]} numbers' worth of bytes")
            for k, name in names.items():
                r = [r for r in rows if r["phase"] == "main" and (r["kind"], r["size"], r["corpus"]) == (k, s, corpus)
                     and r["lr"] == lrs.get(base_kind(k), lrs["dense"])]
                if not r:
                    continue
                acc, vb, tb = (mean([x[f] for x in r]) for f in ("acc", "val_bits", "bits"))
                extra = f"   (its transformer alone {np.mean([x['alone_acc'] for x in r]):.1f}%)" if base_kind(k) == "hybrid" else ""
                print(f"  {name:28s} {len(r)} runs  right {acc[0]:5.1f} ±{acc[1]:.1f}%  val bits {vb[0]:.3f} ±{vb[1]:.3f}"
                      f"  test bits {tb[0]:.3f} ±{tb[1]:.3f}  stored {r[0]['bytes'] / 1024:6.0f} KB{extra}")
    print("\n== time and memory (one job at a time, one core, median of 3)")
    for s in range(3):
        for k, name in names.items():
            r = [r for r in rows if r["phase"] == "bench" and (r["kind"], r["size"]) == (k, s)]
            if r:
                med = lambda f: float(np.median([x[f] for x in r]))
                print(f"  {SIZES[s]:6s} {name:28s} training {med('train_s'):6.0f} s"
                      f"   peak memory {med('peak_mb'):5.0f} MB (Python and text: {med('base_mb'):.0f})")
    print("\n== using a saved model (use.py measure; one core, median of 3)")
    for r in (r for r in rows if r["phase"] == "use"):
        print(f"  {SIZES[r['size']]:6s} {names[r['kind']]:28s} file {r['file_kb']:6.0f} KB   peak memory {r['peak_mb']:4.0f} MB"
              f" (Python and NumPy: {r['alone_mb']:.0f})   {r['chars_per_s']:7.0f} chars/s   opens in {r['load_s'] * 1000:.0f} ms")


def check():
    """The hand-written gradients must agree with nudging the weights."""
    V = 11
    w, _ = init(V, 8, 3, np.float64)
    rng = np.random.default_rng(0)
    w = [a + rng.normal(0, .3, a.shape) for a in w]
    x, y = rng.integers(0, V, (2, 2, 9)).astype(np.int64)
    loss = lambda: -np.log(softmax(forward(w, x, 2)[0])[np.arange(2)[:, None], np.arange(9), y]).mean()
    worst = 0
    for a, g in zip(w, grads(w, x, y, 2)):
        for _ in range(3):
            i = tuple(rng.integers(0, n) for n in a.shape)
            old = a[i]
            a[i] = old + 1e-5
            up = loss()
            a[i] = old - 1e-5
            down = loss()
            a[i] = old
            worst = max(worst, abs((up - down) / 2e-5 - g[i]) / (abs(g[i]) + 1e-4))
    assert worst < 1e-5, worst
    print(f"gradient check: {worst:.1e}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "one":
        one(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))
    else:
        {"sweep": lambda: (check(), sweep(sys.argv[2])), "bench": lambda: bench(sys.argv[2]),
         "report": lambda: report(sys.argv[2])}[cmd]()
