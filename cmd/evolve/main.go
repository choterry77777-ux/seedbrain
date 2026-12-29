// evolve runs a world and logs how its creatures change.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"sort"
	"time"

	"seedbrain/brain"
	"seedbrain/world"
)

func main() {
	seed := flag.Uint64("seed", 1, "")
	secs := flag.Float64("secs", 40, "wall-clock budget")
	ticks := flag.Int("ticks", 1<<30, "")
	pop := flag.Int("pop", 200, "")
	direct := flag.Bool("direct", false, "one gene per wire")
	nolearn := flag.Bool("nolearn", false, "")
	out := flag.String("out", "", "save the surviving DNA here")
	quiet := flag.Bool("quiet", false, "")
	flag.Parse()

	w := world.New(*seed, *pop, *direct, !*nolearn)
	start := time.Now()
	next := int32(1000)
	for int(w.T) < *ticks && time.Since(start).Seconds() < *secs {
		w.Step()
		if w.T == next {
			next += next / 2
			if *quiet {
				continue
			}
			var gen, neu, genes, ate, sick, age float64
			for _, c := range w.All {
				gen += float64(c.Gen)
				neu += float64(c.Neurons)
				genes += float64(len(c.Rules.Genes))
				ate += float64(c.Ate)
				sick += float64(c.Sick)
				age += float64(w.T - c.Born)
			}
			n := float64(len(w.All))
			fmt.Printf("t %7d  alive %3.0f  gen %6.1f  neurons %6.1f  genes %4.1f  good/1k %5.1f  bad/1k %5.1f  births %d\n",
				w.T, n, gen/n, neu/n, genes/n, ate/age*1000, sick/age*1000, w.Births)
		}
	}
	// the elders with most young are the best tested
	sort.Slice(w.All, func(i, j int) bool { return w.All[i].Kids > w.All[j].Kids })
	best, bg, bb := w.All[0], -1e9, 0.0
	for _, c := range w.All[:min(8, len(w.All))] {
		if g, b := world.Trial(c.DNA, 1000, 8, 1500, *direct, !*nolearn); g-b > bg-bb {
			best, bg, bb = c, g, b
		}
	}
	g, b := world.Trial(best.DNA, 5000, 40, 3000, *direct, !*nolearn) // fresh land, so picking the best does not flatter it
	g0, b0 := world.Trial(best.DNA, 5000, 40, 3000, *direct, false)
	e, eb := world.Trial(brain.DNA{}, 5000, 40, 3000, false, false)
	fmt.Printf("RESULT direct=%v learn=%v seed=%d ticks=%d gen=%d neurons=%d genes=%d dna=%d | good %.1f bad %.1f net %.1f | learning off: net %.1f | no brain: net %.1f\n",
		*direct, !*nolearn, *seed, w.T, best.Gen, best.Neurons, len(best.Rules.Genes), len(best.DNA), g, b, g-b, g0-b0, e-eb)
	if *out != "" {
		var dna []string
		for _, c := range append([]*world.Creature{best}, w.All...) {
			dna = append(dna, c.DNA.String())
		}
		j, _ := json.Marshal(dna)
		if err := os.WriteFile(*out, j, 0o644); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	}
}
