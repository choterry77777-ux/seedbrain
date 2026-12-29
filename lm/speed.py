"""A fair speed comparison of the saved models (see fast.c): one core, the same
real text for everyone, one character at a time.

    python3 speed.py            # after use.py save
"""
import seed  # first: it limits the matrix library to one thread
import use

import ctypes as C
import json
import subprocess
import time

import numpy as np

N, START = 20000, 33


def build():
    so = f"{seed.HERE}/libfast.dylib"
    subprocess.run(["clang", "-O3", "-mcpu=native", "-ffast-math", "-DACCELERATE_NEW_LAPACK", "-shared", "-o", so,
                    f"{seed.HERE}/fast.c", f"{seed.HERE}/mem.c", "-framework", "Accelerate"], check=True)
    so = C.CDLL(so)
    so.net_new.restype = C.c_void_p
    so.net_new.argtypes = [C.c_int, C.c_int, C.c_int, C.c_void_p]
    so.net_next.argtypes = [C.c_void_p, C.c_void_p, C.c_long, C.c_void_p]
    so.predict.restype = C.c_long
    so.predict.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_void_p, C.c_long, C.c_long]
    return so


def net(so, w, nh):
    keep = [np.ascontiguousarray(a, np.float32) for a in w]
    pointers = (C.c_void_p * len(keep))(*(a.ctypes.data for a in keep))
    return so.net_new(len(keep[0]), keep[0].shape[1], nh, pointers), keep


def same_as_python(so, w, nh, data):
    """The C transformer must give the scores the Python one was scored with."""
    handle, keep = net(so, w, nh)
    z, worst = np.zeros(len(keep[0]), np.float32), 0.
    for start in range(0, 160, 32):
        out = seed.forward(keep, data[None, start:start + seed.L], nh)[0][0]
        for t in range(32 if start else 0, seed.L):
            so.net_next(handle, data.ctypes.data, start + t + 1, z.ctypes.data)
            worst = max(worst, float(np.abs(z - out[t]).max()))
    assert worst < 1e-2, worst
    return worst


if __name__ == "__main__":
    so = build()
    test = np.ascontiguousarray(seed.load("man")[2], np.uint8)
    V = seed.load("man")[3]
    with open(use.RESULTS, "a") as f:
        for size in (0, 1, 2):
            for kind in use.KINDS:
                w, nh, mem, _ = use.load(kind, size)
                worst = same_as_python(so, w, nh, test) if w is not None else 0.
                speeds = []
                for _ in range(3):
                    handle, keep = net(so, w, nh) if w is not None else (None, None)
                    start = time.time()
                    right = so.predict(handle, mem, V, test.ctypes.data, START, N)
                    speeds.append(N / (time.time() - start))
                row = {"phase": "fast", "kind": kind, "size": size, "chars_per_s": float(np.median(speeds)),
                       "right": 100 * right / N, "differs_by": worst}
                f.write(json.dumps(row) + "\n")
                print(f"{seed.SIZES[size]:6s} {kind:7s} {row['chars_per_s']:8.0f} chars/s   right {row['right']:.1f}%"
                      f"   (C and Python scores differ by at most {worst:.0e})", flush=True)
