package procgen

import (
	"math"

	"github.com/openfluke/welvet/core"
)

// StreamSample is one deterministic input/target pair for live-fit (Lucy / LPD) evaluation.
type StreamSample struct {
	Input  *core.Tensor[float32]
	Target *core.Tensor[float32]
	Class  int
	Window int
}

// AdaptationStream generates a deterministic multi-window classification stream
// with mid-stream concept drift (class prototypes rotate between windows).
// Every machine and backend sees the exact same inputs, targets, and drift schedule.
func AdaptationStream(seed uint64, windows, samplesPerWindow, inDim, numClasses int) []StreamSample {
	if windows < 1 {
		windows = 4
	}
	if samplesPerWindow < 1 {
		samplesPerWindow = 16
	}
	if inDim < 4 {
		inDim = 4
	}
	if numClasses < 2 {
		numClasses = 4
	}

	rng := NewRNG(DeriveSeed(seed, "lpd-stream"))
	// Base prototypes per class: [numClasses][inDim]
	protos := make([][]float32, numClasses)
	for c := 0; c < numClasses; c++ {
		protos[c] = rng.UniformSlice(inDim, 1.0)
		// Normalize prototype for clean margin
		var norm float64
		for _, v := range protos[c] {
			norm += float64(v) * float64(v)
		}
		norm = math.Sqrt(norm)
		if norm > 0 {
			for i := range protos[c] {
				protos[c][i] /= float32(norm)
			}
		}
	}

	out := make([]StreamSample, 0, windows*samplesPerWindow)
	for w := 0; w < windows; w++ {
		// Concept drift: shift class-to-prototype assignment each window
		shift := w % numClasses
		for s := 0; s < samplesPerWindow; s++ {
			cls := (s + w) % numClasses
			protoIdx := (cls + shift) % numClasses
			x := make([]float32, inDim)
			for i := 0; i < inDim; i++ {
				x[i] = protos[protoIdx][i] + rng.SignedFloat32(0.18)
			}
			y := make([]float32, numClasses)
			y[cls] = 1.0
			out = append(out, StreamSample{
				Input:  &core.Tensor[float32]{Shape: []int{1, inDim}, Data: x},
				Target: &core.Tensor[float32]{Shape: []int{1, numClasses}, Data: y},
				Class:  cls,
				Window: w,
			})
		}
	}
	return out
}
