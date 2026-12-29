"""Tiny language models that guess the next character, all with about 110K learned numbers.

    python3 lm.py ../data/text/corpus.txt

Spiking nets: the last 8 characters go to one layer of integrate-and-fire neurons,
then to one output per character. They differ only in how that middle layer learns.
The ordinary LLM is a two-layer transformer.
"""
import os

os.environ["VECLIB_MAXIMUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"  # one job per core
import sys
from multiprocessing import Pool

import numpy as np

C = 8              # characters a spiking net sees
T = 16             # ticks a spiking neuron has to fire in
L, D, FF = 64, 64, 232  # transformer: context, width, hidden
CHARS = int(os.environ.get("CHARS", 3_000_000))  # every model trains on this many characters

raw = np.frombuffer(open(sys.argv[1], "rb").read(), np.uint8)
KINDS, ids = np.unique(raw, return_inverse=True)
V = len(KINDS)
train, val, test = np.split(ids, [int(len(ids) * .85), int(len(ids) * .9)])


def softmax(z):
    p = np.exp(z - z.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return p


def flat(a):
    return a.reshape(-1, a.shape[-1])


def spikes(u):
    """Integrate-and-fire with no leak and a steady input u for T ticks: spikes per tick."""
    return np.floor(np.clip(u, 0, 1) * T) / T


class Spiking:
    """how = "last": only the synapses into the outputs learn.
    how = "feedback": the middle learns too, from the outputs' error sent back over
    fixed random wires (brain-plausible). how = "backprop": the ordinary way."""

    def __init__(self, how):
        rng = np.random.default_rng(1)
        f = lambda *s: rng.standard_normal(s, np.float32)
        H = 1152 if how == "last" else 128  # so that all learn about as many numbers
        self.how, self.window = how, C
        self.W1, self.b1 = f(C * V, H) * .15, np.full(H, -.1, np.float32)
        self.W2, self.b2 = f(H, V) / np.sqrt(H), np.zeros(V, np.float32)
        self.wires = f(V, H)  # never learned, so it could be regenerated from a seed
        self.weights = [self.W2, self.b2] + ([] if how == "last" else [self.W1, self.b1])

    def forward(self, x):
        at = x + np.arange(C) * V
        u = self.W1[at].sum(1) + self.b1
        s = spikes(u)
        return at, u, s, s @ self.W2 + self.b2

    def grads(self, x, y):
        at, u, s, out = self.forward(x)
        err = softmax(out)
        err[np.arange(len(y)), y] -= 1
        err /= len(y)
        g = [s.T @ err, err.sum(0)]
        if self.how != "last":
            back = self.W2.T if self.how == "backprop" else self.wires
            blame = (err @ back) * ((u > 0) & (u < 1))  # only neurons that could fire more or less
            seen = np.zeros((len(y), C * V), np.float32)
            seen[np.arange(len(y))[:, None], at] = 1
            g += [seen.T @ blame, blame.sum(0)]
        return g

    def score(self, x):
        return self.forward(x)[3]


class Transformer:
    window = L

    def __init__(self, how=None, kind=np.float32):
        rng = np.random.default_rng(1)
        f = lambda k, *s: (rng.standard_normal(s) * k).astype(kind)
        z = lambda n: np.zeros(n, kind)
        a = D ** -.5
        self.E, self.P, self.U, self.c = f(.1, V, D), f(.1, L, D), f(a, D, V), z(V)
        self.layers = [[f(a, D, D), f(a, D, D), f(a, D, D), f(a / 2, D, D),
                        f(a * 1.4, D, FF), z(FF), f(FF ** -.5 / 2, FF, D), z(D)] for _ in range(2)]
        self.weights = [self.E, self.P, self.U, self.c] + [w for l in self.layers for w in l]
        self.mask = np.triu(np.full((L, L), -1e9, kind), 1)

    def forward(self, x):
        h, kept = self.E[x] + self.P, []
        for Wq, Wk, Wv, Wo, F1, c1, F2, c2 in self.layers:
            q, k, v = h @ Wq, h @ Wk, h @ Wv
            A = softmax(q @ k.swapaxes(1, 2) / D ** .5 + self.mask)
            o = A @ v
            h1 = h + o @ Wo
            r = np.maximum(h1 @ F1 + c1, 0)
            kept.append((h, q, k, v, A, o, h1, r))
            h = h1 + r @ F2 + c2
        return h @ self.U + self.c, h, kept

    def grads(self, x, y):
        out, h, kept = self.forward(x)
        err = softmax(out)
        err[np.arange(len(x))[:, None], np.arange(L), y] -= 1
        err /= y.size
        gU, gc = flat(h).T @ flat(err), err.sum((0, 1))
        dh, rest = err @ self.U.T, []
        for (Wq, Wk, Wv, Wo, F1, c1, F2, c2), (h0, q, k, v, A, o, h1, r) in zip(self.layers[::-1], kept[::-1]):
            gF2, gc2 = flat(r).T @ flat(dh), dh.sum((0, 1))
            dr = (dh @ F2.T) * (r > 0)
            gF1, gc1 = flat(h1).T @ flat(dr), dr.sum((0, 1))
            dh1 = dh + dr @ F1.T
            gWo, do = flat(o).T @ flat(dh1), dh1 @ Wo.T
            dv, dA = A.swapaxes(1, 2) @ do, do @ v.swapaxes(1, 2)
            da = A * (dA - (dA * A).sum(-1, keepdims=True)) / D ** .5
            dq, dk = da @ k, da.swapaxes(1, 2) @ q
            rest = [flat(h0).T @ flat(dq), flat(h0).T @ flat(dk), flat(h0).T @ flat(dv), gWo, gF1, gc1, gF2, gc2] + rest
            dh = dh1 + dq @ Wq.T + dk @ Wk.T + dv @ Wv.T
        gE = np.eye(V, dtype=dh.dtype)[x.ravel()].T @ flat(dh)
        return [gE, dh.sum(0), gU, gc] + rest

    def score(self, x):
        return self.forward(x)[0]


def check_transformer():
    """The hand-written gradients must agree with nudging the weights."""
    m, rng = Transformer(kind=np.float64), np.random.default_rng(0)
    x, y = rng.integers(0, V, (2, L)), rng.integers(0, V, (2, L))

    def loss():
        return -np.log(softmax(m.forward(x)[0])[np.arange(2)[:, None], np.arange(L), y]).mean()

    worst = 0
    for w, g in zip(m.weights, m.grads(x, y)):
        i = np.unravel_index(np.abs(g).argmax(), g.shape)
        old = w[i]
        w[i] = old + 1e-5
        up = loss()
        w[i] = old - 1e-5
        down = loss()
        w[i] = old
        worst = max(worst, abs((up - down) / 2e-5 - g[i]) / abs(g[i]))
    assert worst < 1e-4, worst
    return worst


def batch(model, data, rng):
    if model.window == C:
        i = rng.integers(0, len(data) - C, 128)
        return data[i[:, None] + np.arange(C)], data[i + C]
    i = rng.integers(0, len(data) - L - 1, 16)
    return data[i[:, None] + np.arange(L)], data[i[:, None] + np.arange(1, L + 1)]


def measure(model, data):
    """Share of next characters guessed right, and bits of surprise per character."""
    if model.window == C:
        x, y = np.lib.stride_tricks.sliding_window_view(data, C)[:-1], data[C:]
        step = 2048
    else:
        n = (len(data) - 1) // L * L
        x, y = data[:n].reshape(-1, L), data[1:n + 1].reshape(-1, L)
        step = 32
    right = bits = 0
    for i in range(0, len(x), step):
        p, t = flat(softmax(model.score(x[i:i + step]))), y[i:i + step].ravel()
        right += (p.argmax(1) == t).sum()
        bits -= np.log2(p[np.arange(len(t)), t] + 1e-12).sum()
    return 100 * right / y.size, bits / y.size


def write(model, start="The command ", n=90):
    rng = np.random.default_rng(4)
    text = [int(np.searchsorted(KINDS, ord(c))) for c in start]
    for _ in range(n):
        if model.window == C:
            p = model.score(np.array([text[-C:]]))[0]
        else:
            x = text[-L:]
            p = model.score(np.array([x + [0] * (L - len(x))]))[0, len(x) - 1]
        text.append(int(rng.choice(V, p=softmax(p.astype(np.float64) / .6))))
    return "".join(chr(KINDS[i]) for i in text)


def run(job):
    name, lr = job
    model = Transformer() if name == "llm" else Spiking(name)
    rng = np.random.default_rng(2)
    steps = CHARS // (128 if model.window == C else 16 * L)
    m, v = [0 * w for w in model.weights], [0 * w for w in model.weights]
    for t in range(1, steps + 1):
        g = model.grads(*batch(model, train, rng))
        a = lr * min(1, 2 * (1 - t / steps) + .05) * (1 - .999 ** t) ** .5 / (1 - .9 ** t)  # Adam, slowing at the end
        for w, gw, mw, vw in zip(model.weights, g, m, v):
            mw *= .9
            mw += .1 * gw
            vw *= .999
            vw += .001 * gw * gw
            w -= a * mw / (np.sqrt(vw) + 1e-8)
    learned = sum(w.size for w in model.weights)
    return name, lr, measure(model, val)[1], *measure(model, test), learned, write(model)


def counting(order):
    """No learning rule at all: remember how often each character followed the last few."""
    n = np.zeros((V,) * order)
    np.add.at(n, tuple(train[i:len(train) - order + 1 + i] for i in range(order)), 1)
    p = (n + .05) / (n + .05).sum(-1, keepdims=True)
    at = tuple(test[i:len(test) - order + 1 + i] for i in range(order - 1))
    y = test[order - 1:]
    return 100 * (p[at].argmax(1) == y).mean(), -np.log2(p[at + (y,)]).mean(), int((n > 0).sum())


if __name__ == "__main__":
    print(f"{len(ids)} characters, {V} kinds; gradient check of the transformer: {check_transformer():.1e}")
    jobs = [(name, lr) for name in ("last", "feedback", "backprop", "llm") for lr in (.001, .003, .01)]
    with Pool(8) as pool:
        done = pool.map(run, jobs, chunksize=1)
    for order, what in ((2, "counting pairs"), (3, "counting triples")):
        acc, bits, size = counting(order)
        print(f"{what:<34s}{size:7d} numbers  right {acc:5.1f}%  bits {bits:.3f}")
    title = {"last": "spiking, only the end learns", "feedback": "spiking, middle learns too",
             "backprop": "spiking, ordinary backpropagation", "llm": "ordinary LLM (transformer)"}
    for name in title:
        _, lr, _, acc, bits, size, text = min((r for r in done if r[0] == name), key=lambda r: r[2])  # step chosen on validation
        print(f"{title[name]:<34s}{size:7d} numbers  right {acc:5.1f}%  bits {bits:.3f}  (step {lr})")
        print(f"    writes: {text}")
