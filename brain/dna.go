package brain

import "math/rand/v2"

// DNA is a string of the bases 0..3 (A C G T), read three at a time.
type DNA []byte

const (
	geneCodons = 17
	MaxGenes   = 24
	geneLen    = 3 + geneCodons*3
)

func (d DNA) String() string {
	s := make([]byte, len(d))
	for i, b := range d {
		s[i] = "ACGT"[b]
	}
	return string(s)
}

// Decode scans for the start codon ATG and reads one gene after each. With
// direct set, each gene may only make one neuron with one connection: the usual
// "write every wire down" encoding.
func (d DNA) Decode(direct, plastic bool) *Rules {
	r := &Rules{Seed: 0x5eedb7a1, W: Column, H: Column, IO: true}
	for i := 0; i+geneLen <= len(d) && len(r.Genes) < MaxGenes; {
		if d[i] != 0 || d[i+1] != 3 || d[i+2] != 2 {
			i++
			continue
		}
		var c [geneCodons]int32
		for k := range c {
			p := d[i+3+k*3:]
			c[k] = int32(p[0])<<4 | int32(p[1])<<2 | int32(p[2])
		}
		i += geneLen
		g := Gene{
			CX: c[0], CY: c[1], R: c[2] * c[2] / 128, Dens: uint32(c[3] + 1),
			Inh: c[4]&3 == 0, Plastic: c[4]&4 != 0 && plastic,
			Thr: 64 + c[5]*8, Keep: uint8(c[6]),
			DX: c[7]*2 - 64, DY: c[8]*2 - 64, Spread: c[9] * c[9] / 128,
			Fan: 1 + c[10]/4, W: 8 + c[11]*8, Delay: 1 + c[12]/8,
			A0: c[13]/8 - 4, A1: c[14]*4 - 128, B0: c[15]/8 - 4, B1: c[16]*4 - 128,
			Forget: c[4] >> 4,
		}
		if direct {
			g.R, g.Dens, g.Spread, g.Fan = 0, 64, 0, 1
		}
		r.Genes = append(r.Genes, g)
		if c[4]&8 != 0 && len(r.Genes) < MaxGenes { // mirrored twin
			g.CY, g.DY = Column-1-g.CY, -g.DY
			r.Genes = append(r.Genes, g)
		}
	}
	return r
}

func RandomDNA(n int, rnd *rand.Rand) DNA {
	d := make(DNA, n)
	for i := range d {
		d[i] = byte(rnd.IntN(4))
	}
	return d
}

// Mutate copies with errors: wrong letters, small slips, and copied or lost stretches.
func (d DNA) Mutate(rnd *rand.Rand, maxLen int) DNA {
	c := append(DNA(nil), d...)
	for n := 1 + rnd.IntN(4); n > 0 && len(c) > 0; n-- {
		c[rnd.IntN(len(c))] = byte(rnd.IntN(4))
	}
	if len(c) > 0 && rnd.IntN(12) == 0 {
		i := rnd.IntN(len(c))
		if rnd.IntN(2) == 0 {
			c = append(c[:i:i], c[i+1:]...)
		} else {
			c = append(c[:i:i], append(DNA{byte(rnd.IntN(4))}, c[i:]...)...)
		}
	}
	if len(c) > geneLen && rnd.IntN(10) == 0 {
		n := 1 + rnd.IntN(geneLen*2)
		i := rnd.IntN(len(c))
		j := min(len(c), i+n)
		if rnd.IntN(2) == 0 {
			c = append(c[:i:i], c[j:]...)
		} else {
			at := rnd.IntN(len(c) + 1)
			c = append(c[:at:at], append(append(DNA(nil), c[i:j]...), c[at:]...)...)
		}
	}
	if len(c) > maxLen {
		c = c[:maxLen]
	}
	return c
}
