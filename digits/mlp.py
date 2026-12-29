"""An ordinary network (backpropagation) with as many learned numbers as each brain.

    python3 mlp.py ../data/mnist
"""
import gzip
import sys

import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else "data/mnist"


def load(name, skip):
    with gzip.open(f"{d}/{name}-ubyte.gz") as f:
        return np.frombuffer(f.read(), np.uint8, offset=skip)


x = load("train-images-idx3", 16).reshape(-1, 784).astype(np.float32) / 255
y = load("train-labels-idx1", 8)
xt = load("t10k-images-idx3", 16).reshape(-1, 784).astype(np.float32) / 255
yt = load("t10k-labels-idx1", 8)
mean = x[:50000].mean(0)
x, xt = x - mean, xt - mean
train, val = slice(0, 50000), slice(50000, 60000)  # same split as digits.c


def run(h, lr, epochs=10, batch=100):
    rng = np.random.default_rng(1)
    w = [(rng.standard_normal(s) * np.sqrt(2 / s[0])).astype(np.float32) if len(s) == 2 else np.zeros(s, np.float32)
         for s in [(784, h), (h,), (h, 10), (10,)]]
    m, v = [np.zeros_like(a) for a in w], [np.zeros_like(a) for a in w]

    def score(a, b):
        hidden = np.maximum(a @ w[0] + w[1], 0)
        return (hidden @ w[2] + w[3]).argmax(1), 100 * (((hidden @ w[2] + w[3]).argmax(1)) == b).mean()

    t, first = 0, 0
    for e in range(epochs):
        order = rng.permutation(50000)
        for i in range(0, 50000, batch):
            a, b = x[order[i:i + batch]], y[order[i:i + batch]]
            hidden = np.maximum(a @ w[0] + w[1], 0)
            out = hidden @ w[2] + w[3]
            p = np.exp(out - out.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            p[np.arange(len(b)), b] -= 1
            p /= len(b)
            back = (p @ w[2].T) * (hidden > 0)
            t += 1
            for k, g in enumerate([a.T @ back, back.sum(0), hidden.T @ p, p.sum(0)]):
                m[k] = .9 * m[k] + .1 * g
                v[k] = .999 * v[k] + .001 * g * g
                w[k] -= lr * (m[k] / (1 - .9 ** t)) / (np.sqrt(v[k] / (1 - .999 ** t)) + 1e-8)
        if e == 0:
            first = score(xt, yt)[1]
    return score(x[val], y[val])[1], first, score(xt, yt)[1], sum(a.size for a in w)


def linear(lr, epochs=10, batch=100):
    """No middle layer at all: the pixels go straight to the ten outputs."""
    rng = np.random.default_rng(1)
    w = [np.zeros((784, 10), np.float32), np.zeros(10, np.float32)]
    m, v = [np.zeros_like(a) for a in w], [np.zeros_like(a) for a in w]
    acc = lambda a, b: 100 * ((a @ w[0] + w[1]).argmax(1) == b).mean()
    t, first = 0, 0
    for e in range(epochs):
        order = rng.permutation(50000)
        for i in range(0, 50000, batch):
            a, b = x[order[i:i + batch]], y[order[i:i + batch]]
            out = a @ w[0] + w[1]
            p = np.exp(out - out.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            p[np.arange(len(b)), b] -= 1
            p /= len(b)
            t += 1
            for k, g in enumerate([a.T @ p, p.sum(0)]):
                m[k] = .9 * m[k] + .1 * g
                v[k] = .999 * v[k] + .001 * g * g
                w[k] -= lr * (m[k] / (1 - .9 ** t)) / (np.sqrt(v[k] / (1 - .999 ** t)) + 1e-8)
        if e == 0:
            first = acc(xt, yt)
    return acc(x[val], y[val]), first, acc(xt, yt), 7850


val_acc, first, last, size, lr = max((*linear(lr), lr) for lr in (.0003, .001, .003))
print(f"{size:6d} learned numbers  {'no middle layer':<18s} 1 pass {first:5.1f}%   10 passes {last:5.1f}%   (step {lr})", flush=True)

for h in (10, 50, 201):
    val_acc, first, last, size, lr = max((*run(h, lr), lr) for lr in (.001, .003))  # step chosen on validation images
    print(f"{size:6d} learned numbers  {'ordinary network':<18s} 1 pass {first:5.1f}%   10 passes {last:5.1f}%   (step {lr})", flush=True)
