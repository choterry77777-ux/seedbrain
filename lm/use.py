"""Using a trained model: train and save each once, then load it in a fresh process
and let it write, measuring memory and speed.

    python3 use.py save                              # every method and size, on the manual pages
    python3 use.py write seed 1 "The shell is "      # load one and write
    python3 use.py measure                           # all of them, three times each, one at a time
"""
import seed  # first: it limits the matrix library to one thread before NumPy loads

import ctypes as C
import json
import os
import resource
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE, L = seed.HERE, seed.L
MODELS = f"{HERE}/../data/models"
RESULTS = f"{HERE}/results.jsonl"
KINDS = ("dense", "seed", "keep", "mem", "hybrid")


def lib():
    so = seed.lib()
    so.mem_next.argtypes = [C.c_void_p, C.c_void_p, C.c_long, C.c_void_p, C.c_void_p]
    so.mem_save.argtypes = [C.c_void_p, C.c_char_p]
    so.mem_load.argtypes = [C.c_char_p]
    so.mem_load.restype = C.c_void_p
    return so


def width(kind, size):
    return {"dense": seed.DENSE, "seed": seed.BIG, "keep": seed.BIG, "hybrid": seed.HALF}[kind][size]


def load(kind, size):
    """Rebuild a model from its file alone: (weights, heads, memory, characters)."""
    base = f"{MODELS}/{kind}-{size}"
    f = np.load(base + ".npz")
    chars, w, nh, mem = f["chars"], None, 0, None
    if kind != "mem":
        d, nh = width(kind, size)
        if kind in ("dense", "hybrid"):
            w = [f[f"w{i}"] for i in range(int(f["n"]))]
        else:  # the seed gives every weight; the file holds what learning changed
            w, big = seed.init(len(chars), d, int(f["seed"]))
            if kind == "seed":  # the seed also says where
                sizes = [w[i].size for i in big]
                count = sum(len(f[f"t{i}"]) for i in big)
                where = np.sort(np.random.default_rng(int(f["seed"]) + 1000).permutation(sum(sizes))[:count])
                start = 0
                for i, n in zip(big, sizes):
                    w[i].ravel()[where[(where >= start) & (where < start + n)] - start] += f[f"t{i}"]
                    start += n
            else:  # one bit per weight says where
                for i in big:
                    at = np.flatnonzero(np.unpackbits(f[f"b{i}"], count=w[i].size))
                    w[i].ravel()[at] += f[f"t{i}"]
            for i in range(len(w)):
                if i not in big:
                    w[i] = f[f"w{i}"]
    if kind in ("mem", "hybrid"):
        mem = lib().mem_load((base + ".mem").encode())
    return w, nh, mem, chars


def save(job):
    kind, size = job
    train, val, test, V = seed.load("man")
    raw = np.frombuffer(open(f"{HERE}/../data/text/man.txt", "rb").read(), np.uint8)
    chars = np.unique(raw)
    rows = [r for r in seed.read(RESULTS) if r["phase"] == "main" and (r["kind"], r["size"], r["corpus"], r["seed"]) == (kind, size, "man", 1)]
    lr = seed.tuned(RESULTS).get(kind, seed.tuned(RESULTS)["dense"])
    base = f"{MODELS}/{kind}-{size}"
    model, extra = None, {"chars": chars}
    if kind != "mem":
        model = seed.Model("half" if kind == "hybrid" else kind, size, V, 1)
        seed.fit(model, train, lr, seed.STEPS, 1)
        if kind in ("dense", "hybrid"):
            extra.update({f"w{i}": a for i, a in enumerate(model.w)}, n=len(model.w))
        else:
            extra.update({f"w{i}": a for i, a in enumerate(model.w) if i not in model.big}, seed=1)
            for i in model.big:
                extra[f"t{i}"] = model.train[i]
                if kind == "keep":
                    bits = np.zeros(model.w[i].size, bool)
                    bits[model.where[i]] = True
                    extra[f"b{i}"] = np.packbits(bits)
    np.savez(base + ".npz", **extra)
    if kind in ("mem", "hybrid"):
        dense_bytes = 4 * sum(a.size for a in seed.init(V, seed.DENSE[size][0], 0)[0])
        mem = seed.Memory(dense_bytes - (model.bytes if model else 0), 1, V, rows[0]["eta"], rows[0]["tau"], model)
        mem.run(train, 1)
        assert lib().mem_save(mem.m, (base + ".mem").encode()) == 0
    if model:  # the file alone must give back exactly the trained model
        w, nh, _, _ = load(kind, size)
        x = test[None, :L]
        assert np.array_equal(seed.forward(w, x, nh)[0], seed.forward(model.w, x, model.nh)[0]), (kind, size)
    return kind, size


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def write(kind, size, prompt="The shell is ", n=200):
    if kind == "none":  # Python and NumPy with no model at all
        return {"peak_mb": peak()}
    start = time.time()
    w, nh, mem, chars = load(kind, size)
    loaded = time.time() - start
    V, rng = len(chars), np.random.default_rng(4)
    so = lib() if mem else None
    text = np.zeros(len(prompt) + n, np.uint8)
    text[:len(prompt)] = np.searchsorted(chars, np.frombuffer(prompt.encode(), np.uint8))
    scores = np.zeros(V, np.float32)
    start = time.time()
    for t in range(len(prompt), len(text)):
        z = seed.forward(w, text[None, max(0, t - L):t], nh)[0][0, -1] if w is not None else None
        if mem:
            base = None if z is None else np.ascontiguousarray(z - z.max(), np.float32)
            so.mem_next(mem, text.ctypes.data, t, None if base is None else base.ctypes.data, scores.ctypes.data)
            z = scores
        p = seed.softmax(z.astype(np.float64) / .6)
        text[t] = rng.choice(V, p=p)
    speed = n / (time.time() - start)
    files = [f"{MODELS}/{kind}-{size}{e}" for e in (".npz", ".mem")]
    return {"load_s": loaded, "chars_per_s": speed, "peak_mb": peak(),
            "file_kb": sum(os.path.getsize(f) for f in files if os.path.exists(f) and not (kind == "mem" and f.endswith(".npz"))) / 1024,
            "text": "".join(chr(chars[i]) for i in text)}


def measure():
    ask = lambda *a: json.loads(subprocess.run([sys.executable, __file__, "one", *a], capture_output=True, text=True, check=True).stdout)
    none = np.median([ask("none", "0")["peak_mb"] for _ in range(3)])
    print(f"Python and NumPy alone: {none:.0f} MB")
    with open(RESULTS, "a") as f:
        for size in (0, 1, 2):
            for kind in KINDS:
                runs = [ask(kind, str(size)) for _ in range(3)]
                med = {k: float(np.median([r[k] for r in runs])) for k in ("load_s", "chars_per_s", "peak_mb", "file_kb")}
                f.write(json.dumps({"phase": "use", "kind": kind, "size": size, "alone_mb": float(none), **med, "text": runs[0]["text"]}) + "\n")
                print(f"{seed.SIZES[size]:6s} {kind:7s} file {med['file_kb']:7.0f} KB   peak {med['peak_mb']:5.0f} MB"
                      f"   load {med['load_s'] * 1000:5.0f} ms   {med['chars_per_s']:7.0f} chars/s\n        {runs[0]['text'][:110]}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "save":
        os.makedirs(MODELS, exist_ok=True)
        subprocess.run(["clang", "-O3", "-mcpu=native", "-shared", "-o", f"{HERE}/libmem.dylib", f"{HERE}/mem.c"], check=True)
        with Pool(seed.WORKERS) as pool:
            for kind, size in pool.imap_unordered(save, [(k, s) for s in (2, 1, 0) for k in KINDS], chunksize=1):
                print("saved", kind, seed.SIZES[size], flush=True)
    elif cmd == "write":
        out = write(sys.argv[2], int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "The shell is ")
        print(out.pop("text"))
        print(out)
    elif cmd == "one":
        print(json.dumps(write(sys.argv[2], int(sys.argv[3]))))
    elif cmd == "measure":
        measure()
