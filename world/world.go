// Package world is an endless land where creatures with grown brains eat,
// starve and breed. Land is a pure function of (seed, cell, time); only eaten
// cells are remembered, and only until they have grown back.
package world

import (
	"math/rand/v2"

	"seedbrain/brain"
)

const (
	Thinks = 6 // brain ticks per world tick
	Sight  = 7
	Season = 2000 // ticks of life before good and bad colours swap
	MaxAge = 6000
	Good   = 40000 // energy, in thousandths
	Bad    = -30000
	Birth  = 200000
	Start  = 100000
	MaxDNA = 3000
)

var Dir = [8][2]int32{{1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}, {0, -1}, {1, -1}}

func mix(x uint64) uint64 {
	x ^= x >> 30
	x *= 0xbf58476d1ce4e5b9
	x ^= x >> 27
	x *= 0x94d049bb133111eb
	return x ^ x>>31
}

func cell(x, y int32) uint64 { return uint64(uint32(x))<<32 | uint64(uint32(y)) }

type Land struct {
	Seed  uint64
	Eaten map[uint64]int32
}

// Food returns 0 for bare ground, otherwise 1 or 2 for the colour growing there.
func (l *Land) Food(x, y, t int32) uint8 {
	c := cell(x, y)
	rich := mix(l.Seed+cell(x>>4, y>>4)*0x9e3779b97f4a7c15) & 255
	h := mix(l.Seed ^ c*0xd6e8feb86659fd93)
	if h&1023 >= rich*rich>>10 {
		return 0
	}
	if at, ok := l.Eaten[c]; ok {
		if t-at < 400+int32(h>>20&511) {
			return 0
		}
		delete(l.Eaten, c)
	}
	return 1 + uint8(h>>10&1)
}

func (l *Land) Sweep(t int32) {
	for c, at := range l.Eaten {
		if t-at > 1000 {
			delete(l.Eaten, c)
		}
	}
}

type Creature struct {
	ID, Parent uint64
	Gen        int
	DNA        brain.DNA
	Rules      *brain.Rules
	Brain      *brain.Lazy
	X, Y       int32
	Head       int32
	Energy     int32
	Born       int32
	Neurons    int
	Ate, Sick  int
	Kids       int
	Gut        uint64
	In         [16]int32 // what each sense is saying
	Out        [brain.NMotor]int32
	eyes       [16][]uint64 // neurons that happened to grow on each sense
	taste      int32
	buf        []brain.Input
}

// Likes is the colour that feeds this creature now; the other one poisons it.
// It is a coin toss at birth and swaps every Season, so no instinct can know it.
func (c *Creature) Likes(t int32) uint8 { return 1 + uint8((c.Gut+uint64((t-c.Born)/Season))&1) }

func NewCreature(d brain.DNA, direct, learn bool) *Creature {
	c := &Creature{DNA: d, Rules: d.Decode(direct, learn), Energy: Start}
	c.Brain = brain.NewLazy(c.Rules, 1)
	if len(c.Rules.Genes) == 0 {
		return c
	}
	for s := uint64(0); s < uint64(c.Rules.Sites()); s++ {
		if c.Rules.First(s) == 255 {
			continue
		}
		c.Neurons++
		if x, y := s%brain.Column, s/brain.Column; x < 4 {
			c.eyes[y/4] = append(c.eyes[y/4], s)
		}
	}
	return c
}

// Senses run top to bottom and mirror around the middle, as do the muscles:
// left eye (two colours), ahead (two colours), good taste, bad taste, hunger, pulse.
func (c *Creature) sense(l *Land, t int32) {
	var see [3][2]int32
	for side := int32(-1); side <= 1; side++ {
		d, e := Dir[(c.Head+side)&7], Dir[(c.Head+side*2)&7]
		for r := int32(1); r <= Sight; r++ {
			for w := int32(0); w <= 1; w++ {
				if side == 0 && w == 1 {
					break
				}
				x, y := c.X+d[0]*r+e[0]*w, c.Y+d[1]*r+e[1]*w
				if f := l.Food(x, y, t); f > 0 {
					see[side+1][f-1] += 360 / (r + w + 1)
				}
			}
		}
	}
	good, bad := max(0, c.taste)*300, max(0, -c.taste)*300
	hunger := max(0, (Start-c.Energy)/400)
	half := [8]int32{0, 0, see[1][0], see[1][1], good, bad, hunger, 90}
	for i, v := range half {
		c.In[i], c.In[15-i] = v, v
	}
	c.In[0], c.In[1], c.In[14], c.In[15] = see[0][0], see[0][1], see[2][1], see[2][0]
}

// Live runs one world tick for one creature.
func (c *Creature) Live(l *Land, t int32) {
	c.sense(l, t)
	c.Out = [brain.NMotor]int32{}
	cost := int32(120 + c.Neurons/8)
	if len(c.Rules.Genes) > 0 {
		c.buf = c.buf[:0]
		for i, v := range c.In {
			if v = min(v, 400); v > 0 {
				for _, s := range c.eyes[i] {
					c.buf = append(c.buf, brain.Input{Site: s, W: v})
				}
			}
		}
		var spikes int64
		for k := 0; k < Thinks; k++ {
			rew := int32(0)
			if k == 0 {
				rew = c.taste
			}
			c.Brain.Step(c.buf, rew)
			spikes += c.Brain.Spikes
			for m, v := range c.Brain.Motor {
				c.Out[m] += v
			}
		}
		if t&31 == 0 {
			c.Brain.Forget()
		}
		cost += int32(min(spikes, 5000))
	}
	c.taste = 0
	if turn := c.Out[3] - c.Out[0]; turn > 100 {
		c.Head = (c.Head + 1) & 7
	} else if turn < -100 {
		c.Head = (c.Head - 1) & 7
	}
	if go_ := c.Out[1] + c.Out[2]; go_ > 100 || go_ > -100 && t&1 == 0 {
		c.X, c.Y = c.X+Dir[c.Head][0], c.Y+Dir[c.Head][1]
		cost += 100
		if f := l.Food(c.X, c.Y, t); f > 0 {
			l.Eaten[cell(c.X, c.Y)] = t
			if f == c.Likes(t) {
				c.Energy += Good
				c.taste = 1
				c.Ate++
			} else {
				c.Energy += Bad
				c.taste = -1
				c.Sick++
			}
		}
	}
	c.Energy -= cost
}

type World struct {
	Land
	T             int32
	Rnd           *rand.Rand
	All           []*Creature
	Cap           int
	Direct, Learn bool
	Births        int
	Starved       int
	next          uint64
}

func New(seed uint64, cap int, direct, learn bool) *World {
	return &World{Land: Land{seed, map[uint64]int32{}}, Rnd: rand.New(rand.NewPCG(seed, 5)), Cap: cap, Direct: direct, Learn: learn}
}

func (w *World) Add(d brain.DNA, x, y int32, gen int, parent uint64) *Creature {
	c := NewCreature(d, w.Direct, w.Learn)
	w.next++
	c.ID, c.Parent, c.Gen, c.Born = w.next, parent, gen, w.T
	c.X, c.Y, c.Head = x, y, int32(w.Rnd.IntN(8))
	c.Gut = w.Rnd.Uint64()
	w.All = append(w.All, c)
	return c
}

// Step lets everyone live for one tick. There is no score: whoever gathers
// enough energy splits in two, whoever runs out dies.
func (w *World) Step() {
	w.T++
	for _, c := range w.All {
		c.Live(&w.Land, w.T)
	}
	n := len(w.All)
	for i := 0; i < n; i++ {
		c := w.All[i]
		if c.Energy < Birth {
			continue
		}
		c.Energy /= 2
		c.Kids++
		k := w.Add(c.DNA.Mutate(w.Rnd, MaxDNA), c.X+int32(w.Rnd.IntN(9)-4), c.Y+int32(w.Rnd.IntN(9)-4), c.Gen+1, c.ID)
		k.Energy = c.Energy
		w.Births++
	}
	live := w.All[:0]
	for _, c := range w.All {
		if c.Energy > 0 && w.T-c.Born < MaxAge {
			live = append(live, c)
		} else {
			w.Starved++
		}
	}
	w.All = live
	for len(w.All) > w.Cap { // crowding kills at random
		i := w.Rnd.IntN(len(w.All))
		w.All[i] = w.All[len(w.All)-1]
		w.All = w.All[:len(w.All)-1]
	}
	for len(w.All) < w.Cap/4 { // newcomers: random DNA, or a survivor's relative
		x, y := int32(w.Rnd.IntN(4096)), int32(w.Rnd.IntN(4096))
		if n := len(w.All); n > 0 && w.Rnd.IntN(4) > 0 {
			p := w.All[w.Rnd.IntN(n)]
			w.Add(p.DNA.Mutate(w.Rnd, MaxDNA), x, y, p.Gen+1, p.ID)
		} else {
			w.Add(brain.RandomDNA(300+w.Rnd.IntN(900), w.Rnd), x, y, 0, 0)
		}
	}
	if w.T&1023 == 0 {
		w.Sweep(w.T)
	}
}

// Trial drops n copies of one DNA into unseen land, one at a time, with no
// births or deaths. It returns good and bad meals per 1000 ticks.
func Trial(d brain.DNA, seed uint64, n, ticks int, direct, learn bool) (good, bad float64) {
	rnd := rand.New(rand.NewPCG(seed, 77))
	for i := 0; i < n; i++ {
		l := &Land{seed + uint64(i)*7919, map[uint64]int32{}}
		c := NewCreature(d, direct, learn)
		c.X, c.Y, c.Head = int32(rnd.IntN(1<<20)), int32(rnd.IntN(1<<20)), int32(rnd.IntN(8))
		c.Gut = uint64(i)
		for t := int32(1); t <= int32(ticks); t++ {
			c.Energy = Start
			c.Live(l, t)
		}
		good += float64(c.Ate)
		bad += float64(c.Sick)
	}
	k := 1000 / float64(n*ticks)
	return good * k, bad * k
}
