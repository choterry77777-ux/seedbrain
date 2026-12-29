# seedbrain

![test](https://github.com/choterry77777-ux/seedbrain/actions/workflows/test.yml/badge.svg)

Experiments in simulating large spiking neural networks cheaply on a laptop (a MacBook Air M2 with 16 GB).

The networks are synthetic, cortex-like sheets: 80% excitatory and 20% inhibitory integrate-and-fire neurons, wired by rules from a seed rather than from real brain data. One tick is 1 ms. The goal was to see how close a laptop can get to the size of a human brain (86 billion neurons) in real time without giving up accuracy or learning, and to measure honestly where it falls short.

There are four engines. The first two give exactly the same results as a conventional simulator that stores every synapse. The last two only match it statistically.

| Engine | Idea | Accuracy |
|---|---|---|
| `brain/` (Go) | Resting neurons and unlearned synapses are not stored. Wiring is recomputed from a hash; only synapses that learning changed are kept | Bit-identical to a reference that stores everything |
| `cortex/cortex.c` | "Stamp" wiring: no synapses are stored. Each spike adds one of 256 shared axon shapes to its neighbourhood | Bit-identical to an optimized conventional engine |
| `cortex/pop.c` | Tracks the voltage distribution of each block of neurons instead of the neurons | Statistics only |
| `cortex/gpu.m` | The same blocks compressed to 12 numbers each, run on the GPU with Metal | Statistics only |

`world/` is an endless procedural world of small creatures that carry the Go brains, and `cmd/evolve` evolves them from DNA.

## Results

All numbers were measured on a MacBook Air M2, 16 GB.

### Lazy engine (`brain/`)

- Matched the full reference bit for bit on 30 random brains (121.4M spikes, 9.0M learned synapses) and 60 creature brains (1.3M spikes). The compared state includes neurons, learned changes and spikes still in flight. Five deliberately broken versions were all caught.
- When activity stays the same, size barely matters: going from 16K to 86B potential neurons took 0.50 → 0.73 ms per tick and 5.0 → 6.2 MB.
- A human-sized address space (86B neurons, 99.7T synapses) with only 58–578 spikes per tick ran at about 1–13 ms per tick. Its data structures peaked at 15–120 MB, and the whole process at 37–187 MB.
- It loses once more than about 0.05% of neurons fire per tick. With whole sheets firing at 1, 2 and 5 Hz (262K neurons × 100 synapses, 65K × 1000) it was 2–4× slower than the ordinary approach, though it used 4.5–18× less memory.

Memory figures count the engine's own data structures unless they say "whole process". An earlier version counted stored synapses more than once when using several threads and reported 2–5× too much.

### Stamp engine (`cortex/cortex.c`)

This was compared with a conventional engine that stores every synapse in 3–4 bytes and is also tiled, SIMD-vectorized and multicore. Every run produced identical spikes.

| Network | Activity | Speed vs conventional | Memory |
|---|---|---|---|
| 262K neurons × 1000 synapses, local wiring | 1 / 2 / 5 Hz | 1.9 / 2.0 / 2.1× faster | 105–118× smaller |
| 262K × 1000, wide wiring | 1 / 2 / 5 Hz | 0.9 / 0.8 / 0.8× (slower) | 114–125× smaller |
| 131K × 7000 | 1 / 2 / 5 Hz | 1.8 / 1.2 / 0.9× | 58× smaller |
| Sudden bursts | | 1.5× | 63× smaller |
| Reward learning | | 1.5× | 102× smaller |
| Spike-timing learning (per synapse) | | 1.0× | 6.4–8.1× smaller |

- `make check` compares a plain reference, the conventional engine and the stamp engine on 32 random networks (0.5–216 Hz, bursts, both kinds of learning). All 32 match exactly.
- The real-time limit is about 4.2M neurons × 1000 synapses at 1 Hz (1.04 ms per tick). 67M neurons take 18.8 ms per tick in 232 MB.
- Sharing 256 axon shapes did not visibly change the dynamics. At 7 Hz, firing rate, irregularity and pairwise correlation with 16, 256 and 65,536 shapes all stayed within the spread you get from re-drawing the wiring (`./bench shapes 7`).

### Group engines (`cortex/pop.c`, `cortex/gpu.m`)

Each g × g block of neurons is replaced by the share of its neurons at each voltage (144 bins, 3 classes for uneven input). The GPU version compresses each block to 12 numbers by balanced truncation, using tables built by `rom.py`.

Accuracy against real neurons with the same wiring rules (1000 synapses, range 100). "Between wirings" is how much the real network itself changes when the random wiring is re-drawn.

| Test | Groups | Mean rate error | Timing error |
|---|---|---|---|
| Sudden bursts, 1M neurons | 128², uncompressed | +4.9% | 14.7% (between wirings 5.7%) |
| Sudden bursts, 1M neurons | 128², 12 numbers, GPU | +7.5% | 23.7% |
| Steady ~5 Hz, 1M neurons | 128², 12 numbers, GPU | +5.1% | |
| Steady 0.5 Hz, 1M neurons | 128², 12 numbers, GPU | +0.1% | |
| Sudden bursts, 4.2M neurons | 512², 12 numbers, GPU | +4.7% | 19.5% (between wirings 5.2%) |
| Steady ~6 Hz, 4.2M neurons | 512², 12 numbers, GPU | +3.1% | |

Speed at human-brain size (85.8B neurons) on the M2 GPU:

| Groups | ms per 1 ms tick | Memory |
|---|---|---|
| 512 × 512 (328K groups) | 0.98–2.2 in short runs, 1.4–1.9 sustained over 30 s | 40 MB |
| 256 × 256 (1.3M groups) | 4.3–8.6 | 150 MB |

So the group engine gets within about 2× of real time at full size, but it is not a simulation of 86 billion individual neurons. Keep these caveats in mind:

- There are no individual neurons. You cannot ask which neuron fired when, and the groups cannot learn.
- In the network used here, firing below about 2 Hz is almost entirely driven by the outside input. Good agreement there means little. The tests that matter are bursts and rates of 4 Hz and above.
- The timing of sudden bursts is off by about 20%, and the swing of total activity is much smaller than in the real network (variance/mean 30 vs 72 at 4.2M neurons). The cause is not known yet.
- Groups were only compared at 1000 synapses per neuron. The 7000-synapse comparison never finished.

## Can a brain like this learn to read digits? (`digits/`)

A first test of whether these ideas help machine learning, on MNIST. It is a small separate program, not the `brain/` engine: 784 spiking pixels, one layer of integrate-and-fire neurons whose wiring comes from a hash and is never stored, and ten output neurons. Only the synapses into the outputs learn. The ordinary network is one hidden layer trained by backpropagation, with the same number of learned numbers.

Test accuracy after 10 passes (50,000 training images):

| Learned numbers | ~8K | ~40K | ~160K |
|---|---|---|---|
| Brain, the `brain/` engine's own learning rule | 11.4% | 8.3% | 7.4% |
| Brain, told only "right" or "wrong" | 93.2% | 95.2% | 95.8% |
| Brain, told the correct digit | 90.0% | 94.5% | 95.8% |
| Ordinary network (backpropagation) | 93.7% | 97.3% | 98.0% |
| Pixels straight to the outputs, no middle layer | 92.6% | | |

- **The ordinary network was better at every size.** The brain came close only at the smallest one, where neither is much better than using the pixels directly.
- The engine's own rule cannot do this at all (chance is 10%): a reward strengthens whatever just fired, without saying which answer it was for. What works is changing only the synapses into the neuron that answered, by how surprising the reward was. That is a known method (logistic bandit learning on random features), close to what the fly's mushroom body is thought to do.
- With only "right or wrong" the brain also learns more slowly: 89–91% after one pass, against 92–96% for the ordinary network.
- One run each, and both were only lightly tuned. At ~8K (both brain rows) and at ~160K ("told the correct digit") the best step size was at the edge of the range tried, so those numbers may be a little low.
- The brain also keeps one average firing rate per middle neuron, about 10% on top of the learned numbers.

```bash
mkdir -p data/mnist && cd data/mnist
for f in train-images-idx3 train-labels-idx1 t10k-images-idx3 t10k-labels-idx1; do
  curl -fsSLO https://ossci-datasets.s3.amazonaws.com/mnist/$f-ubyte.gz
done
cd ../../digits
clang -O3 -mcpu=native -ffast-math digits.c -lz -o digits && ./digits ../data/mnist   # about 8 min
python3 mlp.py ../data/mnist                                                          # needs NumPy
```

## And as a tiny language model? (`lm/`)

The same question for text: guess the next character of 1.9M characters of manual pages. Every model has about 110K learned numbers. The spiking nets see the last 8 characters through one layer of integrate-and-fire neurons (no leak, steady input, so close to a quantized ordinary network; again not the `brain/` engine). The LLM is a two-layer transformer that sees 64 characters.

| Model | Next character right | Bits per character (lower is better) |
|---|---|---|
| Counting character triples (27K numbers) | 41.3% | 2.92 |
| Spiking, only the synapses into the outputs learn | 44.6% | 3.07 |
| Spiking, the middle layer learns too (direct feedback alignment) | 57.7% | 2.42 |
| Spiking, ordinary backpropagation | 58.8% | 2.35 |
| Transformer | 59.2% | 2.15 |

- Letting the middle layer learn was the big step, and the brain-plausible way of doing it came within about 1 point of backpropagation.
- The transformer is still better. After 3M training characters it was about even on accuracy (56.0% vs 56.4%); after 12M, the numbers in the table, it was ahead.
- Nothing here is new: feedback alignment dates from 2016, and spiking language models such as SpikeGPT already exist.
- The step size was chosen on separate validation text; one run each.

```bash
mkdir -p data/text && for p in bash curl rsync ssh ssh_config zshall; do man $p | col -b > data/text/$p.man; done
python3 -c "import glob; t=' '.join(' '.join(open(f, errors='ignore').read() for f in sorted(glob.glob('data/text/*.man'))).split()); open('data/text/corpus.txt','w').write(''.join(c for c in t if 32 <= ord(c) < 127))"
cd lm && CHARS=12000000 python3 lm.py ../data/text/corpus.txt   # needs NumPy
```

## Do the seed and only-store-changes ideas help a language model?

Compared with an ordinary transformer storing the same number of bytes (details, all tables and related work: [`lm/README.md`](lm/README.md)):

- Seeding a 4× larger model did **not** help, and cost more RAM and time.
- A surprise-gated synapse memory wrote much faster and was slightly better on manual pages, but **worse on code**; the surprise rule itself made no measurable difference.
- Training the ordinary transformer 3× longer matched or beat the new methods trained 1×.
- None of this is claimed to be new.

## What is not done

- Creatures that learn within their lifetime. The learning rule was fixed, but it has not been shown to help them yet.
- Zooming in: running groups normally and expanding only the patch you look at into real neurons.
- A viewer that shows neurons firing.
- Any evidence that these ideas help machine learning: the digit and text tests above found none.

## Building and running

You need macOS on Apple Silicon (the C code uses NEON and Metal), Go 1.27+, clang, and Python 3 with NumPy for `rom.py`.

```bash
go test ./brain                  # lazy engine vs full reference (about 1.5 min)
go run ./cmd/bench scale         # also: activity, tune, rate
go run ./cmd/evolve -secs 60     # evolve creatures; -nolearn turns learning off

cd cortex
make                             # builds test, bench and popbench
make check                       # 32 random networks, three engines, must all match
./bench cond                     # stamp vs conventional: 1/2/5 Hz, wide wiring, bursts, learning
./bench size                     # how far the stamp engine scales
./bench shapes 7                 # does sharing axon shapes change the dynamics?

make rom12.bin                   # tables for the group engine, built by rom.py (about a minute)
ROM=rom12.bin GPU=1 ./popbench hard 1000 128   # groups vs 1M real neurons
ROM=rom12.bin GPU=1 ./popbench big 1000 512    # groups vs 4.2M real neurons
ROM=rom12.bin GPU=1 ./popbench size 1000 512   # up to 86B neurons
ROM=rom12.bin GPU=1 ./popbench long 1000 512   # 86B neurons for 30 s
```

Set `KEEP=some/dir` to cache the real-neuron runs that `popbench` compares against.

## Layout

```
brain/      lazy engine, full reference, DNA encoding, tests (Go)
world/      procedural world and creatures (Go)
cmd/bench   benchmarks for the lazy engine
cmd/evolve  evolution of creatures
cortex/     stamp engine, conventional engine, reference, group engines (C, Metal, Python)
digits/     digit reading: spiking brain (C) and ordinary network (NumPy)
lm/         next-character models: spiking nets, transformers, synapse memory (NumPy, C)
```

## Related work

- Generating connectivity on the fly instead of storing it is not new. See Knight & Nowotny, [Larger GPU-accelerated brain simulations with procedural connectivity](https://www.nature.com/articles/s43588-020-00022-7) (Nature Computational Science, 2021). That paper notes that plastic synapses still have to be stored. The lazy engine here regenerates unchanged plastic synapses and stores only the ones learning changed. We did not find this exact combination elsewhere, but we only searched briefly.
- The group engine is a population density method, and the compression is standard balanced truncation.
- In machine learning, [DropBack](https://arxiv.org/abs/1806.06949) regenerates untrained weights from a seed and stores only the tracked ones.

## Credits

- The code, tests and this README were written by Claude Opus 5.6, Claude Opus 5.5 and Claude Sonnet 5.6 (Anthropic's AI models) in Claude Code.
- ChatGPT 6.3 Astra (OpenAI) contributed to brainstorming, research direction discussions, and interpreting experimental results.
- The idea and direction came from [@choterry77777-ux](https://github.com/choterry77777-ux).

## License

MIT. See [LICENSE](LICENSE).
