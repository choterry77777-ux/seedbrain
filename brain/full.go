package brain

import (
	"runtime"
	"sync"
)

type fullSyn struct {
	to    uint32
	w0, d int16
	ep    int32
	g     uint8
	k     uint16
}

// Full is the ordinary way: every neuron and synapse stored, every neuron
// updated on every tick. It is the reference Lazy must match bit for bit.
type Full struct {
	R        *Rules
	T        int32
	g        []uint8
	v, spike []int32
	first    []uint32
	syn      []fullSyn
	in       [MaxDelay + 1][]int32
	pay      ledger
	Motor    [NMotor]int32
	Spikes   int64
	Workers  int
	fired    [][]fired
}

func NewFull(r *Rules) *Full {
	n := int(r.Sites())
	b := &Full{R: r, g: make([]uint8, n), v: make([]int32, n), spike: make([]int32, n), first: make([]uint32, n+1), Workers: runtime.NumCPU()}
	for i := range b.in {
		b.in[i] = make([]int32, n)
	}
	for i := 0; i < n; i++ {
		site := uint64(i)
		b.g[i], b.spike[i] = r.First(site), never
		b.first[i] = uint32(len(b.syn))
		if b.g[i] == 255 {
			continue
		}
		x, y := int64(i)%r.W, int64(i)/r.W
		for g := range r.Genes {
			if !r.bundle(int(b.g[i]), g, site, int32(x&(Column-1)), int32(y&(Column-1))) {
				continue
			}
			q := &r.Genes[g]
			for k := int32(0); k < q.Fan; k++ {
				if to, w0, ok := r.synapse(q, g, site, x, y, k); ok {
					b.syn = append(b.syn, fullSyn{to: uint32(to), w0: int16(w0), g: uint8(g), k: uint16(k)})
				}
			}
		}
	}
	b.first[n] = uint32(len(b.syn))
	return b
}

func (b *Full) Step(in []Input, reward int32) {
	b.T++
	t, r := b.T, b.R
	b.pay.add(t, reward)
	now := int(t) % (MaxDelay + 1)
	cur := b.in[now]
	for _, x := range in {
		cur[x.Site] += x.W
	}
	b.Motor = [NMotor]int32{}
	n := len(b.v)
	w := max(1, b.Workers)
	if len(b.fired) != w {
		b.fired = make([][]fired, w)
	}
	var wg sync.WaitGroup
	for c := 0; c < w; c++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			f := b.fired[c][:0]
			for i := n * c / w; i < n*(c+1)/w; i++ {
				g := b.g[i]
				if g == 255 {
					continue
				}
				q := &r.Genes[g]
				v := leak1(b.v[i], q.Keep)
				if t-b.spike[i] <= Refract {
					v = 0
				} else if v = clamp(v+cur[i], -VMax, VMax); v >= q.Thr {
					f = append(f, fired{uint64(i), b.spike[i], g})
					v, b.spike[i] = 0, t
				}
				b.v[i] = v
			}
			b.fired[c] = f
		}()
	}
	wg.Wait()
	if r.IO {
		for i := range cur {
			if int64(i)%r.W >= MotorX {
				b.Motor[int64(i)/r.W*NMotor/r.H] += cur[i]
			}
		}
	}
	clear(cur)
	b.Spikes = 0
	ep := t / Epoch
	for _, fs := range b.fired {
		b.Spikes += int64(len(fs))
		for _, f := range fs {
			rew := b.pay.owed(f.prev, t)
			syn := b.syn[b.first[f.site]:b.first[f.site+1]]
			for j := range syn {
				s := &syn[j]
				q := &r.Genes[s.g]
				if q.Plastic {
					d := faded(int32(s.d), q.Forget, ep-s.ep)
					s.d = int16(clamp(d+q.learn(t, f.prev, b.spike[s.to], rew), -DMax, DMax))
					s.ep = ep
				}
				b.in[(now+int(q.Delay))%(MaxDelay+1)][s.to] += q.signed(int32(s.w0), int32(s.d))
			}
		}
	}
}

func (b *Full) Bytes() int64 {
	n := int64(len(b.v))
	return n*(1+4+4+4+4*(MaxDelay+1)) + int64(len(b.syn))*16
}

func (b *Full) Digest() (h uint64) {
	for ahead := 1; ahead <= MaxDelay; ahead++ {
		for site, w := range b.in[(int(b.T)+ahead)%(MaxDelay+1)] {
			if w != 0 && b.R.hears(uint64(site)) {
				h += digestInput(uint64(site), ahead, w)
			}
		}
	}
	for i := range b.v {
		if b.g[i] == 255 {
			continue
		}
		sp := b.spike[i]
		if b.T-sp > Window && b.pay.owed(sp, b.T) == 0 {
			sp = never
		}
		if b.v[i] != 0 || sp != never {
			h += digestNeuron(uint64(i), b.v[i], sp, b.pay.owed(sp, b.T))
		}
		for j := b.first[i]; j < b.first[i+1]; j++ {
			s := &b.syn[j]
			if d := faded(int32(s.d), b.R.Genes[s.g].Forget, b.T/Epoch-s.ep); d != 0 {
				h += digestSyn(synKey(uint64(i), int(s.g), int32(s.k)), d)
			}
		}
	}
	return
}
