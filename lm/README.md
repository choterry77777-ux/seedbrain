# Do SeedBrain's ideas help a language model?

SeedBrain stores a brain compactly in two ways: wiring is **regenerated from a seed** instead of stored, and only the synapses that **learning changed** are kept. This experiment applies those ideas to a character-level language model and compares it with an ordinary transformer **given the same number of stored bytes**. It also tries a different learning structure: a memory that grows a synapse when it is surprised.

## Short answer

- **Seeding did not help.** A 4× larger model whose untrained weights come from a seed did about the same as the same model with those weights set to zero, and it needs more RAM and time.
- **The memory is very fast and was slightly better on prose, but worse on code.** Its edge on prose shrank as the models grew (+3.1, +0.9, +0.4 points), and on the two larger sizes its loss was worse than the transformer's.
- **The "surprise" rule made no measurable difference** compared with storing always.
- **All transformers here are under-trained.** Training the ordinary one 3× longer matched or beat every new method trained 1×. Among the 3× runs measured, the seeded model had lower test loss than the 3× transformer in 2 of 4, and the hybrid in 0 of 4.
- **We do not claim anything here is new.** See [Related work](#related-work-and-how-this-differs).

## Methods

All models predict the next printable ASCII character (vocabulary 95).

**Ordinary transformer (baseline).** 2 layers, normalise-then-apply blocks, 1 / 2 / 4 attention heads, width 32 / 70 / 144, feed-forward 4× width, context 64, learned positions, input embedding reused for the output plus a bias. 30,399 / 130,225 / 523,535 weights. Written in NumPy with hand-written gradients (checked against finite differences).

**Seeded 4× transformer.** Width 70 / 144 / 288 (130,225 / 523,535 / 2,042,303 weights). Every weight starts as the seeded random generator gives it. Embeddings, norms and biases are trained and stored in full. In the large matrices (attention and feed-forward) only a subset chosen by the seed is trained, as offsets added to the seeded values. The file stores those offsets and no positions, so it is the same size as the baseline. In the ablation, the untrained large weights are zero instead of random.

**Keep most-changed.** Same 4× model. All weights train for half of the steps; then only the k that moved furthest from their seeded value keep training. Stored: k values plus one bit per large weight.

**Memory only.** No matrices. A "neuron" is a context, the last 0 to 7 characters, found by hashing. All synapses live in one table of the same byte budget as the baseline: 4 bytes each (16-bit tag, 16-bit float weight), 4-way buckets.
1. The score of each next character is the sum, over the eight context lengths, of that synapse's weight times a learned trust for the length. Softmax gives probabilities.
2. If the right character got probability below a threshold (surprise), synapses are created for it, and for the wrong favourite, in all eight contexts. In a full bucket the weakest synapse is forgotten.
3. Existing synapses move by a local delta rule (step × error). No backpropagation.

It reads the training text once. The step size and threshold are picked from 4 combinations on the validation text.

**Half transformer + memory.** A transformer of width 22 / 48 / 99 (15,649 / 63,983 / 253,040 weights) is trained first. A memory using the remaining bytes then reads the training text once and learns corrections on top of its scores.

## Training data

Built by [`corpus.py`](corpus.py) from files already on the machine; the texts are not in this repository. Whitespace is collapsed, only printable ASCII is kept, and each text is 1,919,223 characters. Split in order: 85% training, 5% validation, 10% test.

| Text | Source | SHA-256 |
|---|---|---|
| `man.txt` | `man` pages of bash, curl, rsync, ssh, ssh_config, zshall (macOS 27.0.1); mostly zsh | `8eb87107725861b5b2119bc4438ad9b135e58349e3274b62c52b33961038fc44` |
| `go.txt` | Go 1.27.4 standard library sources without tests, testdata, vendor; fixed shuffle of files; licence header removed | `b9703e71b9c819689a9fd10799ccd58187537caca67f5796845415f0c91cc290` |

A different OS or Go version gives different text, so numbers will not match exactly.

## Training and scoring

- Transformers: 3,000 steps of 16 × 64 characters, Adam (0.9, 0.999), 5% linear warm-up then cosine down to 10%.
- Peak step size chosen from .002 / .005 / .012 / .03 on manual-page validation, at the middle size, 1,500 steps, seed 0: keep 0.002, dense 0.005, seed 0.012, zero 0.012. The hybrid uses the baseline's.
- Test and validation are frozen: nothing learns from them. The transformer scores each character with at least 32 characters before it, and the memory is scored on the same characters.
- Repeats use seeds 1, 2, 3 (mean ± standard deviation). The largest size on code and all 3× runs are single runs.

## Hardware and software

MacBook Air (Mac14,2), Apple M2 (4 performance + 4 efficiency cores), 16 GB. macOS 27.0.1, Python 3.15.2, NumPy 2.5.5 (Accelerate), Apple clang 21.0.0. No GPU. Each job used one matrix-library thread; accuracy jobs ran 4 at a time, timing and memory jobs one at a time. Other desktop apps were open.

## Accuracy and loss

"Loss" is cross-entropy in bits per character (lower is better). Every method in a table stores the same number of bytes.

#### Manual pages (English), ~30K weights' worth of storage (119 KB)

| Method | Next char right (%) | Validation loss (bits/char) | Test loss (bits/char) | Runs |
|---|---|---|---|---|
| Ordinary transformer | 53.5 ± 0.2 | 2.279 ± 0.002 | 2.466 ± 0.009 | 3 |
| Seeded 4× transformer | 54.2 ± 0.1 | 2.244 ± 0.018 | 2.427 ± 0.010 | 3 |
| … same, untrained weights zero (ablation) | 54.7 ± 0.1 | 2.219 ± 0.007 | 2.406 ± 0.004 | 3 |
| 4×, keep most-changed | 48.2 ± 0.3 | 2.559 ± 0.009 | 2.728 ± 0.009 | 3 |
| Memory only | 56.6 ± 0.1 | 2.174 ± 0.011 | 2.391 ± 0.004 | 3 |
| … same, store always (ablation) | 56.3 ± 0.1 | 2.186 ± 0.012 | 2.404 ± 0.004 | 3 |
| Half transformer + memory | 54.7 ± 0.1 | 2.280 ± 0.009 | 2.503 ± 0.009 | 3 |

#### Manual pages (English), ~120K weights' worth of storage (509 KB)

| Method | Next char right (%) | Validation loss (bits/char) | Test loss (bits/char) | Runs |
|---|---|---|---|---|
| Ordinary transformer | 58.6 ± 0.1 | 1.965 ± 0.004 | 2.164 ± 0.007 | 3 |
| Seeded 4× transformer | 59.1 ± 0.2 | 1.933 ± 0.004 | 2.147 ± 0.006 | 3 |
| … same, untrained weights zero (ablation) | 59.1 ± 0.2 | 1.935 ± 0.010 | 2.146 ± 0.010 | 3 |
| 4×, keep most-changed | 58.2 ± 0.1 | 1.996 ± 0.004 | 2.192 ± 0.002 | 3 |
| Memory only | 59.5 ± 0.1 | 1.970 ± 0.001 | 2.196 ± 0.002 | 3 |
| … same, store always (ablation) | 59.4 ± 0.1 | 1.971 ± 0.000 | 2.197 ± 0.001 | 3 |
| Half transformer + memory | 59.8 ± 0.2 | 1.936 ± 0.009 | 2.171 ± 0.004 | 3 |

#### Manual pages (English), ~520K weights' worth of storage (2045 KB)

| Method | Next char right (%) | Validation loss (bits/char) | Test loss (bits/char) | Runs |
|---|---|---|---|---|
| Ordinary transformer | 60.1 ± 0.2 | 1.870 ± 0.007 | 2.080 ± 0.007 | 3 |
| Seeded 4× transformer | 60.0 ± 0.2 | 1.873 ± 0.010 | 2.088 ± 0.010 | 3 |
| … same, untrained weights zero (ablation) | not measured | not measured | not measured | 0 |
| 4×, keep most-changed | 59.9 ± 0.3 | 1.876 ± 0.008 | 2.086 ± 0.009 | 3 |
| Memory only | 60.5 ± 0.0 | 1.908 ± 0.001 | 2.130 ± 0.002 | 3 |
| … same, store always (ablation) | not measured | not measured | not measured | 0 |
| Half transformer + memory | 61.9 ± 0.1 | 1.791 ± 0.003 | 2.026 ± 0.007 | 3 |

#### Go standard library (code), ~30K weights' worth of storage (119 KB)

| Method | Next char right (%) | Validation loss (bits/char) | Test loss (bits/char) | Runs |
|---|---|---|---|---|
| Ordinary transformer | 38.4 ± 0.7 | 2.880 ± 0.009 | 3.622 ± 0.051 | 3 |
| Seeded 4× transformer | 40.5 ± 0.2 | 2.756 ± 0.003 | 3.473 ± 0.017 | 3 |
| … same, untrained weights zero (ablation) | 40.4 ± 1.2 | 2.736 ± 0.008 | 3.463 ± 0.052 | 3 |
| 4×, keep most-changed | 37.6 ± 1.1 | 3.146 ± 0.002 | 3.645 ± 0.034 | 3 |
| Memory only | 37.1 ± 0.2 | 2.817 ± 0.010 | 4.009 ± 0.041 | 3 |
| … same, store always (ablation) | 37.7 ± 0.6 | 2.822 ± 0.006 | 3.978 ± 0.045 | 3 |
| Half transformer + memory | 36.3 ± 0.8 | 2.884 ± 0.045 | 3.852 ± 0.052 | 3 |

#### Go standard library (code), ~120K weights' worth of storage (509 KB)

| Method | Next char right (%) | Validation loss (bits/char) | Test loss (bits/char) | Runs |
|---|---|---|---|---|
| Ordinary transformer | 45.2 ± 0.2 | 2.285 ± 0.007 | 3.252 ± 0.084 | 3 |
| Seeded 4× transformer | 45.4 ± 0.9 | 2.260 ± 0.002 | 3.271 ± 0.018 | 3 |
| … same, untrained weights zero (ablation) | 46.7 ± 0.9 | 2.274 ± 0.005 | 3.159 ± 0.071 | 3 |
| 4×, keep most-changed | 44.1 ± 0.8 | 2.365 ± 0.008 | 3.247 ± 0.071 | 3 |
| Memory only | 43.4 ± 0.2 | 2.439 ± 0.004 | 3.554 ± 0.023 | 3 |
| … same, store always (ablation) | 43.0 ± 0.3 | 2.436 ± 0.007 | 3.561 ± 0.010 | 3 |
| Half transformer + memory | 45.0 ± 0.4 | 2.289 ± 0.017 | 3.295 ± 0.026 | 3 |

#### Go standard library (code), ~520K weights' worth of storage (2045 KB)

| Method | Next char right (%) | Validation loss (bits/char) | Test loss (bits/char) | Runs |
|---|---|---|---|---|
| Ordinary transformer | 46.3 | 2.155 | 3.251 | 1 |
| Seeded 4× transformer | 47.6 | 2.109 | 3.227 | 1 |
| … same, untrained weights zero (ablation) | not measured | not measured | not measured | 0 |
| 4×, keep most-changed | 47.8 | 2.124 | 3.155 | 1 |
| Memory only | 44.7 | 2.280 | 3.419 | 1 |
| … same, store always (ablation) | not measured | not measured | not measured | 0 |
| Half transformer + memory | 47.4 | 2.058 | 3.121 | 1 |

### Control: 3× longer training (9,000 steps, one run each)

Next character right (%) / test loss (bits). The memory still reads the text once.

| Text | Size | Ordinary 3× | Seeded 3× | Half + memory 3× |
|---|---|---|---|---|
| Manual pages | ~30K | 56.6 / 2.304 | 57.2 / 2.275 | 55.7 / 2.438 |
| Manual pages | ~120K | 61.2 / 2.045 | 61.2 / 2.041 | 60.7 / 2.118 |
| Manual pages | ~520K | 62.8 / 1.974 | not measured | not measured |
| Go standard library | ~30K | 42.7 / 3.393 | 40.8 / 3.535 | 38.7 / 3.809 |
| Go standard library | ~120K | 47.7 / 3.149 | 48.5 / 3.278 | 46.3 / 3.243 |
| Go standard library | ~520K | 50.9 / 2.978 | not measured | not measured |

## Memory and training time

Peak RAM is the whole process. Training processes use about 88 MB and writing processes about 33 MB before any model exists. Training time is for one core; transformer times are extrapolated from 80 timed steps, the memory's is one full pass without the settings search. The transformer is NumPy and the memory is C, so training times are not a pure method comparison.

| Size | Method | Training time | Peak RAM, training | Saved file | Peak RAM, writing (NumPy path) |
|---|---|---|---|---|---|
| ~30K | Ordinary transformer | 10 s | 97 MB | 125 KB | 42 MB |
| ~30K | Seeded 4× transformer | 24 s | 109 MB | 125 KB | 45 MB |
| ~30K | 4×, keep most-changed | 21 s | 110 MB | 127 KB | 43 MB |
| ~30K | Memory only | 6 s | 94 MB | 119 KB | 40 MB |
| ~30K | Half transformer + memory | 19 s | 97 MB | 125 KB | 42 MB |
| ~120K | Ordinary transformer | 22 s | 110 MB | 515 KB | 43 MB |
| ~120K | Seeded 4× transformer | 43 s | 136 MB | 515 KB | 52 MB |
| ~120K | 4×, keep most-changed | 42 s | 146 MB | 517 KB | 48 MB |
| ~120K | Memory only | 6 s | 94 MB | 509 KB | 40 MB |
| ~120K | Half transformer + memory | 30 s | 107 MB | 515 KB | 43 MB |
| ~520K | Ordinary transformer | 44 s | 134 MB | 2051 KB | 47 MB |
| ~520K | Seeded 4× transformer | 108 s | 218 MB | 2051 KB | 79 MB |
| ~520K | 4×, keep most-changed | 106 s | 212 MB | 2053 KB | 60 MB |
| ~520K | Memory only | 7 s | 94 MB | 2045 KB | 42 MB |
| ~520K | Half transformer + memory | 48 s | 125 MB | 2051 KB | 46 MB |

## Writing speed

Characters per second on one core, predicting 20,000 characters of real test text one at a time. In the **fair** column everything is in C ([`fast.c`](fast.c)) and the transformer reuses each position's keys and values; its scores match the NumPy model to within 3e-05.

| Size | Method | Fair (all C, with reuse) | vs ordinary | Naive (NumPy transformer, recomputes 64 characters) |
|---|---|---|---|---|
| ~30K | Ordinary transformer | 175,097 | 1.0× | 4,446 |
| ~30K | Seeded 4× transformer | 36,474 | 0.2× | 3,214 |
| ~30K | 4×, keep most-changed | 36,413 | 0.2× | 3,112 |
| ~30K | Memory only | 477,314 | 2.7× | 64,602 |
| ~30K | Half transformer + memory | 169,120 | 1.0× | 4,154 |
| ~120K | Ordinary transformer | 35,943 | 1.0× | 2,981 |
| ~120K | Seeded 4× transformer | 20,035 | 0.6× | 1,933 |
| ~120K | 4×, keep most-changed | 20,029 | 0.6× | 1,975 |
| ~120K | Memory only | 379,737 | 10.6× | 57,721 |
| ~120K | Half transformer + memory | 68,518 | 1.9× | 3,076 |
| ~520K | Ordinary transformer | 18,980 | 1.0× | 1,941 |
| ~520K | Seeded 4× transformer | 6,231 | 0.3× | 1,065 |
| ~520K | 4×, keep most-changed | 6,379 | 0.3× | 990 |
| ~520K | Memory only | 320,960 | 16.9× | 50,479 |
| ~520K | Half transformer + memory | 17,169 | 0.9× | 2,530 |

An earlier draft said the memory wrote 26× faster than the transformer. That compared C with a naive NumPy transformer and is **withdrawn**; use the fair column. The naive column for the memory also includes Python overhead.

## What failed, and limitations

- Seeded random weights: no gain over zeros, more RAM (the generated weights must be held in memory to multiply with them) and slower.
- Keep most-changed: worse than the baseline at the smallest size.
- Surprise gating: no measurable effect.
- Memory only: worse than the transformer on code at every size.
- The first speed comparison was unfair (above).
- Tiny, character-level models on 1.9M characters of two texts. None of them writes sensible text. Nothing here says what happens at 100× the size, which would also need far more text.
- The memory's settings were searched differently from the transformer's step size.
- Creating synapses only on surprise, hashing contexts and seeding weights all have clear precedents (below).

## Reproduce

Needs macOS on Apple Silicon, clang, Go (only as a source of code text) and Python 3 with NumPy. `results.jsonl` holds the raw results used above; the sweep skips jobs already in it, so **move it away first** to start from scratch. For speed rows the last one per model counts (earlier ones were timed while other jobs ran).

```bash
cd lm
mv results.jsonl results.published.jsonl   # to rerun from scratch
python3 corpus.py                          # build the two texts
python3 seed.py sweep results.jsonl        # all accuracy runs (about 1.5 hours on the M2)
python3 use.py save                        # train and save one model of each kind
python3 use.py measure                     # RAM, file size, naive writing speed
python3 seed.py bench results.jsonl        # training time and peak RAM
python3 speed.py                           # fair writing speed
python3 seed.py report results.jsonl
python3 use.py write hybrid 2 "The shell is "
```

## Related work and how this differs

This was a short search, not a survey. We do not claim novelty.

| Work | What it does | How this experiment differs |
|---|---|---|
| [DropBack](https://arxiv.org/abs/1806.06949) (Golub et al., 2018) | Trains only the weights with the largest accumulated gradients; the rest are regenerated from a seed | "Keep most-changed" is a cruder version. "Seeded" picks the trained weights at random, so no positions are stored |
| [Randomly weighted networks](https://arxiv.org/abs/1802.00844) (Rosenfeld & Tsotsos, 2018) | Learns only a small portion of the weights of deep CNNs | Same idea as "seeded", here on a small transformer |
| [TAGE branch predictor](https://jilp.org/vol8/v8paper1.pdf) (Seznec & Michaud, 2006) | Tagged, hashed tables over several history lengths; new entries are allocated on mispredictions | **The closest mechanism to the memory.** TAGE predicts branches; the memory predicts characters by summing all lengths with learned trust |
| PPM and [context mixing](https://en.wikipedia.org/wiki/Context_mixing) (PAQ) | Predict text from several context lengths, adapting online | Very close in spirit; context mixing is far more refined than this |
| [Neural cache](https://arxiv.org/abs/1612.04426) (Grave et al., 2016), [kNN-LM](https://arxiv.org/abs/1911.00172) (Khandelwal et al., 2019) | Add a memory on top of a trained language model | The memory here is a fixed-size table of weights, not stored activations or neighbours |
| [Engram](https://arxiv.org/abs/2601.07372) (Cheng et al., 2026) | Hashed n-gram memory inside large models, trained by gradient descent and gated by the hidden state | Ours is trained separately by a local rule and only adjusts output scores |
| [In-gram](https://arxiv.org/abs/2612.39155) (Aquino-Michaels, 2026) | Per-session n-gram memory inside a hybrid model, written at every position, trained end to end | Ours is not trained end to end |
| [Bigger Model or Bigger Table?](https://arxiv.org/abs/2611.34725) (Kocur, 2026) | Measures how much transformer an n-gram table module can replace | A far larger and better controlled version of our size comparison |
| [Titans](https://arxiv.org/abs/2501.00663) (Behrouz et al., 2024) | Neural memory updated at test time, driven by a gradient-based surprise | Our surprise is just a probability threshold, and it did not matter |
