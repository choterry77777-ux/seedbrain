// Package brain simulates spiking brains whose wiring is never stored.
//
// Wiring is a pure function of (DNA, site). A neuron only occupies memory while
// it differs from its resting state, and a synapse only while learning has moved
// it away from the value its DNA gives. All state is integer, so "back to rest"
// is exact and forgetting it cannot change any later result.
package brain

const (
	Column   = 64 // DNA describes one Column x Column patch; bigger brains repeat it
	Window   = 32 // ticks in which two spikes count as related
	Refract  = 2
	MaxDelay = 8
	VMax     = 4095
	WMax     = 1023
	DMax     = 512
	Epoch    = 256 // ticks per forgetting step
	never    = int32(-1 << 30)
	NMotor   = 4
	MotorX   = 60 // in IO brains, sites with x >= MotorX are muscle
)

func mix(x uint64) uint64 {
	x ^= x >> 30
	x *= 0xbf58476d1ce4e5b9
	x ^= x >> 27
	x *= 0x94d049bb133111eb
	return x ^ x>>31
}

// Gene is one cell-type rule: where it grows, how it fires, where its axons go,
// and how those axons learn.
type Gene struct {
	CX, CY, R      int32
	Dens           uint32 // of 64
	Inh, Plastic   bool
	Far            bool
	Thr            int32
	Keep           uint8 // index into leak tables
	DX, DY, Spread int32
	Fan            int32
	W              int32
	Delay          int32
	A0, A1, B0, B1 int32
	Forget         int32
}

type Rules struct {
	Genes []Gene
	Seed  uint64
	W, H  int64 // sheet size in sites
	IO    bool  // muscle strip at the right edge
}

func (r *Rules) Sites() int64 { return r.W * r.H }

func (r *Rules) has(g int, site uint64, lx, ly int32) bool {
	q := &r.Genes[g]
	dx, dy := lx-q.CX, ly-q.CY
	if dx*dx+dy*dy > q.R*q.R {
		return false
	}
	return q.Dens >= 64 || uint32(mix(r.Seed^site*0x9e3779b97f4a7c15^uint64(g+1)<<56)&63) < q.Dens
}

// First returns the gene that sets the neuron's body, or 255 if nothing grows here.
func (r *Rules) First(site uint64) uint8 {
	x, y := int64(site)%r.W, int64(site)/r.W
	if r.IO && x >= MotorX {
		return 255
	}
	lx, ly := int32(x&(Column-1)), int32(y&(Column-1))
	for g := range r.Genes {
		if r.has(g, site, lx, ly) {
			return uint8(g)
		}
	}
	return 255
}

// bundle reports whether gene g adds axons to a neuron whose body comes from
// gene first. A neuron excites or inhibits, never both.
func (r *Rules) bundle(first, g int, site uint64, lx, ly int32) bool {
	return g == first || g > first && r.Genes[g].Inh == r.Genes[first].Inh && r.has(g, site, lx, ly)
}

// synapse k of gene g at site: target and unsigned base weight. ok=false if the
// axon runs off the sheet.
func (r *Rules) synapse(q *Gene, g int, site uint64, x, y int64, k int32) (target uint64, w int32, ok bool) {
	h := mix(r.Seed + site*0x9e3779b97f4a7c15 + uint64(g)<<50 + uint64(k)<<40)
	dx, dy := int64(q.DX), int64(q.DY)
	if q.Far {
		dx, dy = dx*32, dy*32
	}
	if s := uint64(q.Spread); s > 0 {
		n := s + 1
		dx += int64((h&0xfff)*n>>12+(h>>12&0xfff)*n>>12) - int64(s)
		dy += int64((h>>24&0xfff)*n>>12+(h>>36&0xfff)*n>>12) - int64(s)
	}
	x, y = x+dx, y+dy
	if x < 0 || y < 0 || x >= r.W || y >= r.H {
		return 0, 0, false
	}
	return uint64(y*r.W + x), q.W*int32(192+(h>>48&127))>>8 + 1, true
}

func synKey(site uint64, g int, k int32) uint64 { return site<<16 | uint64(g)<<10 | uint64(k) }

// leak tables: jump[keep][b][v] is v after 2^b ticks of leaking.
const jumpBits = 9

var jump [64][jumpBits][VMax + 1]int16

func init() {
	for k := range jump {
		f := int32(184 + k)
		for v := range jump[k][0] {
			jump[k][0][v] = int16(int32(v) * f >> 8)
		}
		for b := 1; b < jumpBits; b++ {
			for v := range jump[k][b] {
				jump[k][b][v] = jump[k][b-1][jump[k][b-1][v]]
			}
		}
	}
}

func leak1(v int32, keep uint8) int32 {
	f := int32(184) + int32(keep)
	if v < 0 {
		return -(-v * f >> 8)
	}
	return v * f >> 8
}

// leakN equals n applications of leak1.
func leakN(v int32, keep uint8, n int32) int32 {
	if v == 0 || n == 0 {
		return v
	}
	if n >= 1<<jumpBits {
		return 0 // every table reaches 0 well before this; checked in tests
	}
	neg := v < 0
	if neg {
		v = -v
	}
	t := &jump[keep]
	for b := 0; n != 0; b, n = b+1, n>>1 {
		if n&1 != 0 {
			v = int32(t[b][v])
		}
	}
	if neg {
		return -v
	}
	return v
}

func clamp(v, lo, hi int32) int32 { return max(lo, min(hi, v)) }

// faded is a learned change after some forgetting steps.
func faded(d, forget, epochs int32) int32 {
	if epochs <= 0 || forget == 0 {
		return d
	}
	f := int64(forget) * int64(epochs)
	switch {
	case int64(d) > f:
		return d - int32(f)
	case int64(d) < -f:
		return d + int32(f)
	}
	return 0
}

// ledger is the history of reward. A neuron's spike earns whatever reward comes
// within Window after it (or before its next spike); that is settled only when
// the neuron next fires, so idle neurons cost nothing even while they are owed.
type ledger struct{ at, sum []int32 }

func (l *ledger) add(t, r int32) {
	if r != 0 {
		l.at, l.sum = append(l.at, t), append(l.sum, l.upTo(t)+r)
	}
}

func (l *ledger) upTo(t int32) int32 {
	for i := len(l.at) - 1; i >= 0; i-- {
		if l.at[i] <= t {
			return l.sum[i]
		}
	}
	return 0
}

func (l *ledger) owed(spike, t int32) int32 {
	if len(l.at) == 0 || spike == never {
		return 0
	}
	return clamp(l.upTo(min(t, spike+Window))-l.upTo(spike), -4, 4)
}

// learn returns the change to a synapse when its source fires at t. prev is the
// source's previous spike, post the target's latest spike, rew what prev earned.
// The reward part needs no spike in the target, like odour learning in flies.
func (q *Gene) learn(t, prev, post, rew int32) (d int32) {
	if rew > 0 {
		d = q.A1 * rew
	} else {
		d = -q.B1 * rew
	}
	if t-post <= Window {
		if t-prev <= Window && post > prev {
			return d + q.A0
		}
		return d + q.B0
	}
	return d
}

func (q *Gene) signed(w0, d int32) int32 {
	w := clamp(w0+d, 0, WMax)
	if q.Inh {
		return -w
	}
	return w
}
