package brain

import "sync"

// Input is outside current pushed into one site.
type Input struct {
	Site uint64
	W    int32
}

type nstate struct {
	key             uint64 // site+1, 0 = free slot
	last, spike, in int32
	v               int16
	g               uint8
}

// lesson is what one neuron has learned on the axons of one gene.
type lesson struct {
	ep int32
	d  []int16
}

type fired struct {
	site uint64
	prev int32
	g    uint8
}

type shard struct {
	n       []nstate
	nn      int
	d       map[uint64]*lesson // by synKey of the first axon
	touched []int32
	fired   []fired
	motor   [NMotor]int32
	syn     int64
	_       [64]byte
}

// Lazy holds only what differs from rest.
type Lazy struct {
	R      *Rules
	T      int32
	sh     []shard
	box    [MaxDelay + 1][][][]uint64 // slot, src shard, dst shard: site<<12 | w+2048
	pay    ledger
	Motor  [NMotor]int32
	Spikes int64 // neurons that fired this tick
	Syn    int64 // synapses those spikes went through
	Busy   int64 // neurons that received anything this tick
}

func NewLazy(r *Rules, shards int) *Lazy {
	b := &Lazy{R: r, sh: make([]shard, shards)}
	for i := range b.sh {
		b.sh[i].n, b.sh[i].d = make([]nstate, 64), map[uint64]*lesson{}
	}
	for s := range b.box {
		b.box[s] = make([][][]uint64, shards)
		for i := range b.box[s] {
			b.box[s][i] = make([][]uint64, shards)
		}
	}
	return b
}

func (b *Lazy) owner(site uint64) int {
	if len(b.sh) == 1 {
		return 0
	}
	return int(mix(site>>6) % uint64(len(b.sh)))
}

// neighbours along x share a cache line
func slot(site uint64, mask int) int { return int(mix(site>>3)<<3|site&7) & mask }

func (s *shard) find(site uint64) *nstate {
	m := len(s.n) - 1
	for i := slot(site, m); ; i = (i + 1) & m {
		if e := &s.n[i]; e.key == site+1 {
			return e
		} else if e.key == 0 {
			return nil
		}
	}
}

func (s *shard) rebuild(size int, keep func(*nstate) bool) {
	old := s.n
	s.n, s.nn = make([]nstate, size), 0
	for i := range old {
		if e := &old[i]; e.key != 0 && keep(e) {
			j := slot(e.key-1, size-1)
			for s.n[j].key != 0 {
				j = (j + 1) & (size - 1)
			}
			s.n[j] = *e
			s.nn++
		}
	}
}

// fade brings a lesson up to date and reports whether anything is left of it.
func (l *lesson) fade(forget, ep int32) (left bool) {
	for k, d := range l.d {
		n := faded(int32(d), forget, ep-l.ep)
		l.d[k] = int16(n)
		left = left || n != 0
	}
	l.ep = ep
	return
}

func (b *Lazy) each(f func(i int)) {
	if len(b.sh) == 1 {
		f(0)
		return
	}
	var wg sync.WaitGroup
	for i := range b.sh {
		wg.Add(1)
		go func() { defer wg.Done(); f(i) }()
	}
	wg.Wait()
}

// Step advances one tick.
func (b *Lazy) Step(in []Input, reward int32) {
	b.T++
	t := b.T
	b.pay.add(t, reward)
	now := int(t) % (MaxDelay + 1)
	b.each(func(i int) { b.receive(i, now, in) })
	b.each(func(i int) { b.send(i, now) })
	b.Motor = [NMotor]int32{}
	b.Spikes, b.Syn, b.Busy = 0, 0, 0
	for i := range b.sh {
		s := &b.sh[i]
		for m := range s.motor {
			b.Motor[m] += s.motor[m]
		}
		b.Spikes += int64(len(s.fired))
		b.Syn += s.syn
		b.Busy += int64(len(s.touched))
		for d := range b.box[now][i] {
			b.box[now][i][d] = b.box[now][i][d][:0]
		}
	}
}

func (b *Lazy) receive(i, now int, in []Input) {
	s, r, t := &b.sh[i], b.R, b.T
	s.touched, s.fired, s.motor = s.touched[:0], s.fired[:0], [NMotor]int32{}
	add := func(site uint64, w int32) {
		if r.IO && int64(site)%r.W >= MotorX {
			s.motor[int64(site)/r.W*NMotor/r.H] += w
			return
		}
		m := len(s.n) - 1
		j := slot(site, m)
		for s.n[j].key != site+1 {
			if s.n[j].key != 0 {
				j = (j + 1) & m
				continue
			}
			g := r.First(site)
			if g == 255 {
				return
			}
			if s.nn*3 >= len(s.n)*2 {
				s.rebuild(len(s.n)*2, func(*nstate) bool { return true })
				s.touched = s.touched[:0]
				for q := range s.n {
					if s.n[q].key != 0 && s.n[q].last == t {
						s.touched = append(s.touched, int32(q))
					}
				}
				m = len(s.n) - 1
				for j = slot(site, m); s.n[j].key != 0; j = (j + 1) & m {
				}
			}
			s.n[j] = nstate{key: site + 1, last: t - 1, spike: never, g: g}
			s.nn++
			break
		}
		e := &s.n[j]
		if e.last != t {
			e.v = int16(leakN(int32(e.v), r.Genes[e.g].Keep, t-e.last))
			e.last, e.in = t, 0
			s.touched = append(s.touched, int32(j))
		}
		e.in += w
	}
	for src := range b.box[now] {
		for _, ev := range b.box[now][src][i] {
			add(ev>>12, int32(ev&4095)-2048)
		}
	}
	for _, x := range in {
		if b.owner(x.Site) == i {
			add(x.Site, x.W)
		}
	}
	for _, j := range s.touched {
		e := &s.n[j]
		if t-e.spike <= Refract {
			e.v = 0
			continue
		}
		v := clamp(int32(e.v)+e.in, -VMax, VMax)
		if v >= r.Genes[e.g].Thr {
			s.fired = append(s.fired, fired{e.key - 1, e.spike, e.g})
			v, e.spike = 0, t
		}
		e.v = int16(v)
	}
}

func (b *Lazy) send(i, now int) {
	s, r, t := &b.sh[i], b.R, b.T
	ep := t / Epoch
	s.syn = 0
	for _, f := range s.fired {
		rew := b.pay.owed(f.prev, t)
		x, y := int64(f.site)%r.W, int64(f.site)/r.W
		lx, ly := int32(x&(Column-1)), int32(y&(Column-1))
		for g := int(f.g); g < len(r.Genes); g++ {
			if !r.bundle(int(f.g), g, f.site, lx, ly) {
				continue
			}
			q := &r.Genes[g]
			out := b.box[(now+int(q.Delay))%(MaxDelay+1)][i]
			var les *lesson
			if q.Plastic {
				if les = s.d[synKey(f.site, g, 0)]; les != nil {
					les.fade(q.Forget, ep)
				}
			}
			hebb := q.Plastic && q.A0|q.B0 != 0
			for k := int32(0); k < q.Fan; k++ {
				to, w0, ok := r.synapse(q, g, f.site, x, y, k)
				if !ok {
					continue
				}
				s.syn++
				own := b.owner(to)
				d := int32(0)
				if q.Plastic {
					if les != nil {
						d = int32(les.d[k])
					}
					post := never
					if hebb {
						if p := b.sh[own].find(to); p != nil {
							post = p.spike
						}
					}
					d = clamp(d+q.learn(t, f.prev, post, rew), -DMax, DMax)
					if d != 0 && les == nil {
						les = &lesson{ep, make([]int16, q.Fan)}
						s.d[synKey(f.site, g, 0)] = les
					}
					if les != nil {
						les.d[k] = int16(d)
					}
				}
				if w := q.signed(w0, d); w != 0 {
					out[own] = append(out[own], to<<12|uint64(w+2048))
				}
			}
		}
	}
}

// atRest reports whether an entry is indistinguishable from an untouched neuron.
func (b *Lazy) atRest(e *nstate) bool {
	return b.T-e.spike > Window && b.pay.owed(e.spike, b.T) == 0 && leakN(int32(e.v), b.R.Genes[e.g].Keep, b.T-e.last) == 0
}

// Forget frees everything that is back at rest. It never changes later results.
func (b *Lazy) Forget() {
	b.each(func(i int) {
		s := &b.sh[i]
		live := 0
		for j := range s.n {
			if e := &s.n[j]; e.key != 0 && !b.atRest(e) {
				live++
			}
		}
		size := 64
		for size*2 < live*4 {
			size *= 2
		}
		s.rebuild(size, func(e *nstate) bool { return !b.atRest(e) })
		for key, l := range s.d {
			if !l.fade(b.R.Genes[key>>10&63].Forget, b.T/Epoch) {
				delete(s.d, key)
			}
		}
	})
}

// Stored is what is in memory now: neurons, changed synapses, bytes.
func (b *Lazy) Stored() (neurons, synapses int, bytes int64) {
	for i := range b.sh {
		s := &b.sh[i]
		neurons += s.nn
		n := 0 // this shard's alone
		for _, l := range s.d {
			n += len(l.d)
		}
		synapses += n
		bytes += int64(cap(s.n))*32 + int64(len(s.d))*72 + int64(n)*2 + int64(cap(s.touched))*4 + int64(cap(s.fired))*16
	}
	bytes += int64(cap(b.pay.at)+cap(b.pay.sum)) * 4
	for _, a := range b.box {
		for _, c := range a {
			for _, e := range c {
				bytes += int64(cap(e)) * 8
			}
		}
	}
	return
}

// Fired calls f for every neuron that fired on the last tick.
func (b *Lazy) Fired(f func(site uint64, gene uint8)) {
	for i := range b.sh {
		for _, x := range b.sh[i].fired {
			f(x.site, x.g)
		}
	}
}

func digestNeuron(site uint64, v, spike, owed int32) uint64 {
	return mix(mix(mix(site+1)+uint64(uint32(v))<<32+uint64(uint32(spike))) + uint64(uint32(owed)))
}

// digestInput is what will reach a site, ahead ticks from now.
func digestInput(site uint64, ahead int, w int32) uint64 {
	return mix(mix(site+5) + uint64(ahead)<<32 + uint64(uint32(w)))
}

// hears reports whether input to a site has any effect: a muscle or a neuron.
func (r *Rules) hears(site uint64) bool {
	return r.IO && int64(site)%r.W >= MotorX || r.First(site) != 255
}
func digestSyn(key uint64, d int32) uint64 { return mix(mix(key+7) ^ uint64(uint32(d))) }

// Digest covers everything that can change later results, ignoring how it is
// stored: neurons, learned changes, and spikes that have not arrived yet.
func (b *Lazy) Digest() (h uint64) {
	for ahead := 1; ahead <= MaxDelay; ahead++ {
		sum := map[uint64]int32{}
		for _, from := range b.box[(int(b.T)+ahead)%(MaxDelay+1)] {
			for _, events := range from {
				for _, ev := range events {
					sum[ev>>12] += int32(ev&4095) - 2048
				}
			}
		}
		for site, w := range sum {
			if w != 0 && b.R.hears(site) {
				h += digestInput(site, ahead, w)
			}
		}
	}
	for i := range b.sh {
		s := &b.sh[i]
		for j := range s.n {
			e := &s.n[j]
			if e.key == 0 || b.atRest(e) {
				continue
			}
			sp := e.spike
			if b.T-sp > Window && b.pay.owed(sp, b.T) == 0 {
				sp = never
			}
			h += digestNeuron(e.key-1, leakN(int32(e.v), b.R.Genes[e.g].Keep, b.T-e.last), sp, b.pay.owed(sp, b.T))
		}
		for key, l := range s.d {
			for k, d := range l.d {
				if d := faded(int32(d), b.R.Genes[key>>10&63].Forget, b.T/Epoch-l.ep); d != 0 {
					h += digestSyn(key|uint64(k), d)
				}
			}
		}
	}
	return
}
