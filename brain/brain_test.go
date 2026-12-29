package brain

import (
	"fmt"
	"math/rand/v2"
	"sync/atomic"
	"testing"
)

func TestLeakJumpEqualsSteps(t *testing.T) {
	for k := 0; k < 64; k++ {
		for v := int32(-VMax); v <= VMax; v += 13 {
			x := v
			for n := int32(1); n <= 1<<jumpBits; n++ {
				x = leak1(x, uint8(k))
				if got := leakN(v, uint8(k), n); got != x {
					t.Fatalf("keep %d v %d n %d: %d want %d", k, v, n, got, x)
				}
			}
			if x != 0 {
				t.Fatalf("keep %d v %d never reaches rest", k, v)
			}
		}
	}
}

// busySheet returns a busy multi-gene sheet with learning, forgetting and both signs.
func busySheet(w, h int64, rnd *rand.Rand) *Rules {
	r := &Rules{Seed: rnd.Uint64(), W: w, H: h}
	for g := 0; g < 5; g++ {
		r.Genes = append(r.Genes, Gene{
			CX: int32(rnd.IntN(64)), CY: int32(rnd.IntN(64)), R: int32(15 + rnd.IntN(40)), Dens: uint32(20 + rnd.IntN(45)),
			Inh: g%4 == 3, Plastic: g%2 == 0, Far: g == 4 && w > 2048, Thr: int32(80 + rnd.IntN(150)), Keep: uint8(rnd.IntN(64)),
			DX: int32(rnd.IntN(41) - 20), DY: int32(rnd.IntN(41) - 20), Spread: int32(4 + rnd.IntN(20)),
			Fan: int32(8 + rnd.IntN(24)), W: int32(20 + rnd.IntN(80)), Delay: int32(1 + rnd.IntN(MaxDelay)),
			A0: int32(rnd.IntN(6)), A1: int32(rnd.IntN(9) - 4), B0: int32(-rnd.IntN(6)), B1: int32(rnd.IntN(9) - 4),
			Forget: int32(rnd.IntN(3)),
		})
	}
	return r
}

func compare(t *testing.T, r *Rules, shards, ticks int, rnd *rand.Rand) (spikes int64, learned int) {
	t.Helper()
	a, b := NewLazy(r, shards), NewFull(r)
	b.Workers = 1 // tests already run side by side
	for i := 0; i < ticks; i++ {
		var in []Input
		if i%200 < 120 { // bursts, then silence so things really return to rest
			for k := 0; k < 30; k++ {
				in = append(in, Input{uint64(rnd.Int64N(r.Sites())), int32(rnd.IntN(700) - 100)})
			}
		}
		rew := int32(0)
		if rnd.IntN(20) == 0 {
			rew = int32(rnd.IntN(7) - 3)
		}
		a.Step(in, rew)
		b.Step(in, rew)
		if i%37 == 0 {
			a.Forget()
		}
		if a.Spikes != b.Spikes || a.Motor != b.Motor {
			t.Fatalf("tick %d: spikes %d/%d motor %v/%v", i, a.Spikes, b.Spikes, a.Motor, b.Motor)
		}
		if i%10 == 0 && a.Digest() != b.Digest() {
			t.Fatalf("tick %d: states differ", i)
		}
		spikes += a.Spikes
	}
	if a.Digest() != b.Digest() {
		t.Fatal("final states differ")
	}
	_, learned, _ = a.Stored()
	return
}

func TestLazyMatchesFull(t *testing.T) {
	var spikes, learned, busy atomic.Int64
	t.Run("brains", func(t *testing.T) {
		for seed := uint64(0); seed < 30; seed++ {
			t.Run(fmt.Sprint(seed), func(t *testing.T) {
				t.Parallel()
				rnd := rand.New(rand.NewPCG(seed, 1))
				s, l := compare(t, busySheet(128, 128, rnd), 1+int(seed%5), 1200, rnd)
				spikes.Add(s)
				learned.Add(int64(l))
				if s > 10000 {
					busy.Add(1)
				}
			})
		}
	})
	t.Logf("%d spikes, %d learned synapses, %d busy brains", spikes.Load(), learned.Load(), busy.Load())
	if !t.Failed() && (busy.Load() < 10 || learned.Load() < 10000) {
		t.Fatal("test brains too quiet to prove anything")
	}
}

func TestCreatureBrainsMatchFull(t *testing.T) {
	var spikes atomic.Int64
	t.Run("brains", func(t *testing.T) {
		for seed := uint64(0); seed < 60; seed++ {
			t.Run(fmt.Sprint(seed), func(t *testing.T) {
				t.Parallel()
				rnd := rand.New(rand.NewPCG(seed, 2))
				s, _ := compare(t, RandomDNA(6000, rnd).Decode(seed%2 == 0, true), 1, 500, rnd)
				spikes.Add(s)
			})
		}
	})
	t.Logf("%d spikes", spikes.Load())
	if spikes.Load() < 1000 {
		t.Fatal("too quiet")
	}
}

// The same lesson must cost the same whichever shard holds it.
func TestStoredCountsEachSynapseOnce(t *testing.T) {
	r := busySheet(128, 128, rand.New(rand.NewPCG(1, 1)))
	size := func(shard int) int64 {
		b := NewLazy(r, 4)
		b.sh[shard].d[0] = &lesson{d: make([]int16, 1000)}
		_, synapses, bytes := b.Stored()
		if synapses != 1000 {
			t.Fatalf("%d synapses, want 1000", synapses)
		}
		return bytes
	}
	if first, last := size(0), size(3); first != last {
		t.Fatalf("shard 0 costs %d bytes, shard 3 costs %d", first, last)
	}
}

// Two states that differ only in a spike still on its way are not the same state.
func TestDigestSeesSpikesInFlight(t *testing.T) {
	rnd := rand.New(rand.NewPCG(3, 1))
	r := busySheet(128, 128, rnd)
	a, b := NewLazy(r, 3), NewFull(r)
	for i := 0; i < 50; i++ {
		var in []Input
		for k := 0; k < 30; k++ {
			in = append(in, Input{uint64(rnd.Int64N(r.Sites())), 400})
		}
		a.Step(in, 0)
		b.Step(in, 0)
	}
	if a.Digest() != b.Digest() {
		t.Fatal("states differ before any change")
	}
	site := uint64(0)
	for !r.hears(site) {
		site++
	}
	next := int(a.T+1) % (MaxDelay + 1)
	lazy, full := a.Digest(), b.Digest()
	a.box[next][0][a.owner(site)] = append(a.box[next][0][a.owner(site)], site<<12|(2048+500))
	b.in[next][site] += 500
	if a.Digest() == lazy || b.Digest() == full {
		t.Fatal("digest did not notice a spike in flight")
	}
	if a.Digest() != b.Digest() {
		t.Fatal("the same spike in flight gives different digests")
	}
}
