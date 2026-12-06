package suites

import (
	"fmt"
	"math"
	"strings"

	"github.com/openfluke/welvet/architecture"
	"github.com/openfluke/welvet/core"
	"github.com/openfluke/welvet/layers/dense"
	"github.com/openfluke/welvet/layers/parallel"
	"github.com/openfluke/welvet/nativecpp"
	"github.com/openfluke/welvet/quant"
	"github.com/openfluke/welvet/runtime/accel"
	"github.com/openfluke/welvet/runtime/placement"

	"github.com/openfluke/welvet.atlas/internal/ledger"
)

// PreflightBackend verifies that backendID actually initializes and executes a
// tiny 2x2 Float32 Dense forward pass on this native host (catching missing GPU
// drivers such as ROCm on an NVIDIA-only box or headless WebGPU).
func PreflightBackend(backendID string) error {
	l, err := dense.NewConfigured(2, 2, core.ActivationLinear, core.DTypeFloat32, quant.FormatNone, []float32{1, 0, 0, 1})
	if err != nil {
		return err
	}
	s, err := parallel.NewStack(l)
	if err != nil {
		return err
	}
	if _, err := PlaceStack(s, backendID); err != nil {
		return err
	}
	in := &core.Tensor[float32]{Shape: []int{1, 2}, Data: []float32{0.5, -0.5}}
	if _, _, err := parallel.ForwardStack(s, in); err != nil {
		return err
	}
	return nil
}

// PlaceStack configures every child in s to execute on backendID via Welvet's
// official placement + accel routing system (no silent CPU fallback).
func PlaceStack(s *parallel.Stack, backendID string) (core.Backend, error) {
	b, err := accel.Parse(backendID)
	if err != nil {
		return 0, err
	}
	if err := accel.Ensure(b); err != nil {
		return b, err
	}
	cfg := nativecpp.ExecConfig{Default: nativecpp.FromCoreBackend(b)}
	if err := placement.Stack(s, cfg, "atlas", "0"); err != nil {
		// Fallback to direct Stack Exec assignment for ops without ApplyExecConfig.
		s.Exec.Backend = b
		s.SyncChildExec()
	}
	s.Exec.Backend = b
	return b, nil
}

// PlaceGrid configures every enabled cell in g to execute on backendID.
func PlaceGrid(g *architecture.Grid, backendID string) (core.Backend, error) {
	b, err := accel.Parse(backendID)
	if err != nil {
		return 0, err
	}
	if err := accel.Ensure(b); err != nil {
		return b, err
	}
	cfg := nativecpp.ExecConfig{Default: nativecpp.FromCoreBackend(b)}
	if err := placement.Grid(g, cfg, "atlas"); err != nil {
		g.Exec.Backend = b
	}
	g.Exec.Backend = b
	return b, nil
}

// ClassifyError distinguishes honest backend non-support from unexpected runtime errors.
func ClassifyError(err error) string {
	if err == nil {
		return ledger.StatusPass
	}
	msg := strings.ToLower(err.Error())
	unsupportedHints := []string{
		"unsupported",
		"not supported",
		"unavailable",
		"not implemented",
		"no compatible",
		"not found",
		"requires fp64",
		"float32 only",
		"packed",
		"needs sync",
		"no gpu",
		"no opencl",
		"no vulkan",
		"no cuda",
		"no metal",
		"no rocm",
	}
	for _, h := range unsupportedHints {
		if strings.Contains(msg, h) {
			return ledger.StatusUnsupported
		}
	}
	return ledger.StatusError
}

// CompareTensors computes max_abs_diff, max_rel_diff, MSE, and cosine similarity
// between a backend output tensor and the Go cpu_tiled reference tensor.
func CompareTensors(ref, got *core.Tensor[float32]) (maxAbs, maxRel, mse, cosSim float64, err error) {
	if ref == nil || got == nil {
		return 0, 0, 0, 0, fmt.Errorf("nil tensor")
	}
	if len(ref.Data) != len(got.Data) {
		return 0, 0, 0, 0, fmt.Errorf("length mismatch: ref=%d got=%d", len(ref.Data), len(got.Data))
	}
	if len(ref.Data) == 0 {
		return 0, 0, 0, 1.0, nil
	}
	var sumSq, dot, normA, normB float64
	for i := range ref.Data {
		a := float64(ref.Data[i])
		b := float64(got.Data[i])
		if math.IsNaN(a) || math.IsNaN(b) || math.IsInf(a, 0) || math.IsInf(b, 0) {
			return math.Inf(1), math.Inf(1), math.Inf(1), 0, fmt.Errorf("non-finite value at index %d (ref=%v got=%v)", i, a, b)
		}
		d := math.Abs(a - b)
		if d > maxAbs {
			maxAbs = d
		}
		rel := d / (1e-6 + math.Abs(a))
		if rel > maxRel {
			maxRel = rel
		}
		sumSq += d * d
		dot += a * b
		normA += a * a
		normB += b * b
	}
	mse = sumSq / float64(len(ref.Data))
	if normA > 0 && normB > 0 {
		cosSim = dot / (math.Sqrt(normA) * math.Sqrt(normB))
	} else if normA == 0 && normB == 0 {
		cosSim = 1.0
	}
	return maxAbs, maxRel, mse, cosSim, nil
}
