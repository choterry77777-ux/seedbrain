// bench compares the lazy engine with the ordinary one, then runs a sheet with
// as many potential neurons as a human brain.
package main

import (
	"fmt"
	"math/rand/v2"
	"os"
	"runtime"
	"runtime/debug"
	"strconv"
	"time"

	"seedbrain/brain"
)

// cortex: 80% excitatory, 20% inhibitory, local axons plus some long ones.
// drive is the total excitation one spike hands out; above roughly 4000 activity
// feeds itself and spreads over the whole sheet like a seizure.
func cortex(side int64, fan int32, plastic bool, drive int32) *brain.Rules {
	far := fan / 5
	w := drive / fan
	g := func(dens uint32, inh, isFar bool, fan, w int32) brain.Gene {
		return brain.Gene{CX: 32, CY: 32, R: 63, Dens: dens, Inh: inh, Far: isFar, Plastic: plastic && !inh,
			Thr: 200, Keep: 40, Spread: 20, Fan: fan, W: w, Delay: 2, A0: 2, A1: 2, B0: -2, B1: 0, Forget: 1}
	}
	fg := g(64, false, true, far, w)
	fg.DX, fg.Delay = 20, 8
	return &brain.Rules{Seed: 42, W: side, H: side, Genes: []brain.Gene{
		g(51, false, false, fan-far, w), g(64, true, false, min(fan, 1000), w*4), fg}}
}

// poke drives a square patch in the middle of the sheet.
func poke(r *brain.Rules, patch int64, n int, rnd *rand.Rand) []brain.Input {
	in := make([]brain.Input, n)
	for i := range in {
		x, y := (r.W-patch)/2+rnd.Int64N(patch), (r.H-patch)/2+rnd.Int64N(patch)
		in[i] = brain.Input{Site: uint64(y*r.W + x), W: 400}
	}
	return in
}

const (
	calm     = 2000
	maxBytes = 4 << 30
)

type result struct {
	ms, spikes float64
	bytes      int64
	digest     uint64
	neurons    int
	syn        int
	events     float64
	busy       float64
}

func run(r *brain.Rules, lazy bool, patch int64, n, warm, ticks int) (o result) {
	rnd := rand.New(rand.NewPCG(7, 7))
	var l *brain.Lazy
	var f *brain.Full
	if lazy {
		l = brain.NewLazy(r, runtime.NumCPU())
	} else {
		f = brain.NewFull(r)
	}
	var start time.Time
	var ev int64
	for i := 0; i < warm+ticks; i++ {
		if i == warm {
			start = time.Now()
		}
		in := poke(r, patch, n, rnd)
		if lazy {
			l.Step(in, 0)
			if i%32 == 31 {
				l.Forget()
			}
			if _, _, b := l.Stored(); b > o.bytes {
				if o.bytes = b; b > maxBytes {
					fmt.Println("stopped: activity needs more than 4 GB")
					os.Exit(1)
				}
			}
			if i >= warm {
				o.spikes += float64(l.Spikes)
				ev += l.Syn
				o.busy += float64(l.Busy) / float64(ticks)
			}
		} else {
			f.Step(in, 0)
			if i >= warm {
				o.spikes += float64(f.Spikes)
			}
		}
	}
	o.ms = time.Since(start).Seconds() * 1000 / float64(ticks)
	o.spikes /= float64(ticks)
	o.events = float64(ev) / time.Since(start).Seconds()
	if lazy {
		o.digest = l.Digest()
		o.neurons, o.syn, _ = l.Stored()
	} else {
		o.digest, o.bytes = f.Digest(), f.Bytes()
	}
	return
}

func mb(b int64) string { return fmt.Sprintf("%.1f MB", float64(b)/1e6) }

func main() {
	debug.SetMemoryLimit(5 << 30)
	switch os.Args[1] {
	case "scale": // same activity, bigger brain
		for _, side := range []int64{128, 256, 512, 1024, 4096, 32768, 293258} {
			r := cortex(side, 100, true, calm)
			l := run(r, true, 96, 150, 100, 200)
			fmt.Printf("neurons %12d  lazy %7.2f ms/tick %9s  spikes/tick %5.0f", side*side, l.ms, mb(l.bytes), l.spikes)
			if side <= 1024 {
				f := run(r, false, 96, 150, 100, 200)
				fmt.Printf("  | full %7.2f ms/tick %9s  same=%v", f.ms, mb(f.bytes), f.digest == l.digest)
			}
			fmt.Println()
			runtime.GC()
		}
	case "activity": // same brain, more and more of it busy
		r := cortex(512, 100, true, calm)
		for _, c := range [][2]int{{32, 20}, {64, 80}, {128, 320}, {256, 1280}, {512, 5120}} {
			l, f := run(r, true, int64(c[0]), c[1], 60, 60), run(r, false, int64(c[0]), c[1], 60, 60)
			fmt.Printf("active %6.3f%%  lazy %7.2f ms  full %7.2f ms  speedup %5.2fx  mem %s / %s  same=%v\n",
				l.spikes/262144*100, l.ms, f.ms, f.ms/l.ms, mb(l.bytes), mb(f.bytes), l.digest == f.digest)
		}
	case "tune": // does activity stay where it is put?
		for _, d := range []int32{1500, 3000, 6000, 9000, 12000, 26000} {
			a, b := run(cortex(256, 100, true, d), true, 96, 150, 150, 100), run(cortex(512, 100, true, d), true, 96, 150, 150, 100)
			fmt.Printf("drive %6d  spikes/tick: side 256 %6.0f, side 512 %6.0f\n", d, a.spikes, b.spikes)
		}
	case "rate": // whole sheet firing evenly at a target mean rate, 1 tick = 1 ms
		for _, c := range [][2]int{{512, 100}, {256, 1000}} {
			side := int64(c[0])
			r := cortex(side, int32(c[1]), true, calm)
			all := float64(side * side)
			for _, hz := range []float64{1, 2, 5} {
				want := hz * all / 1000
				n := want
				for i := 0; i < 3; i++ { // find the outside input that gives this rate
					n *= want / run(r, true, side, int(n), 60, 60).spikes
				}
				l, f := run(r, true, side, int(n), 200, 300), run(r, false, side, int(n), 200, 300)
				fmt.Printf("%7.0f neurons x %4d  %.2f Hz  fired/tick %5.0f  took part/tick %6.0f (%4.1f%%)  held %6d | lazy %7.2f ms %8s | full %7.2f ms %8s | time %.2fx mem %.1fx same=%v\n",
					all, c[1], l.spikes/all*1000, l.spikes, l.busy, l.busy/all*100, l.neurons, l.ms, mb(l.bytes), f.ms, mb(f.bytes),
					f.ms/l.ms, float64(f.bytes)/float64(l.bytes), l.digest == f.digest)
			}
		}
	case "human":
		patch, _ := strconv.Atoi(os.Args[2])
		n, _ := strconv.Atoi(os.Args[3])
		r := cortex(293258, 1200, true, calm)
		o := run(r, true, int64(patch), n, 60, 100)
		pot := 293258. * 293258 * (0.797*1200 + 0.203*1000)
		fmt.Printf("potential neurons %.3g, synapses %.3g (stored the usual way: %.0f TB at 8 bytes)\n", 293258.*293258, pot, pot*8/1e12)
		fmt.Printf("%.1f ms/tick, peak %s, %.0f spikes/tick, %.1fM synapse events/s, in memory: %d neurons, %d learned synapses\n",
			o.ms, mb(o.bytes), o.spikes, o.events/1e6, o.neurons, o.syn)
	}
}
