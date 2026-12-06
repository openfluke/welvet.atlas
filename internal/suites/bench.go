package suites

import (
	"runtime"
	"sort"
	"time"

	"github.com/openfluke/welvet/core"
	"github.com/openfluke/welvet/layers/parallel"
	"github.com/openfluke/welvet/quant"

	"github.com/openfluke/welvet.atlas/internal/ledger"
	"github.com/openfluke/welvet.atlas/internal/procgen"
)

// BenchCell is one standardized cross-backend throughput & latency benchmark.
type BenchCell struct {
	Backend   string
	ModelSize string
	DType     core.DType
	Format    quant.Format
	TrainMode parallel.TrainMode
	Seed      uint64
}

// Key returns the canonical ledger CellKey.
func (c BenchCell) Key() string {
	return ledger.MakeCellKey(
		"bench",
		c.Backend,
		"mlp",
		c.ModelSize,
		c.DType.String(),
		c.Format.String(),
		TrainModeName(c.TrainMode),
		c.Seed,
	)
}

// PlanBench builds the deterministic cross-backend benchmark cells for one backend.
func PlanBench(prof ProfileConfig, backendID string) []BenchCell {
	seed := DefaultBaseSeed
	if len(prof.Seeds) > 0 {
		seed = prof.Seeds[0]
	}
	var cells []BenchCell
	for _, size := range prof.ModelSizes {
		for _, dt := range prof.DTypes {
			for _, mode := range prof.TrainModes {
				if IsMeshMode(mode) {
					continue
				}
				cells = append(cells, BenchCell{
					Backend:   backendID,
					ModelSize: size,
					DType:     dt,
					Format:    quant.FormatNone,
					TrainMode: mode,
					Seed:      seed,
				})
			}
		}
		for _, qf := range prof.QuantFormats {
			if qf == quant.FormatNone {
				continue
			}
			cells = append(cells, BenchCell{
				Backend:   backendID,
				ModelSize: size,
				DType:     core.DTypeFloat32,
				Format:    qf,
				TrainMode: parallel.ModeNormalBP,
				Seed:      seed,
			})
		}
	}
	return cells
}

// RunBenchCell executes one standardized model benchmark on backendID.
func RunBenchCell(version, deviceID string, prof ProfileConfig, cell BenchCell) ledger.Record {
	rec := ledger.Record{
		CellKey:       cell.Key(),
		WelvetVersion: version,
		DeviceID:      deviceID,
		Suite:         "bench",
		Backend:       cell.Backend,
		Layer:         "mlp",
		ModelSize:     cell.ModelSize,
		DType:         cell.DType.String(),
		QuantFormat:   cell.Format.String(),
		TrainMode:     TrainModeName(cell.TrainMode),
		Seed:          cell.Seed,
		Timestamp:     time.Now().UTC().Format(time.RFC3339),
	}

	var mBefore, mAfter runtime.MemStats
	runtime.ReadMemStats(&mBefore)

	model, err := procgen.BuildModel(cell.ModelSize, cell.DType, cell.Format, cell.Seed)
	if err != nil {
		rec.Status = ClassifyError(err)
		rec.Note = "build: " + err.Error()
		return rec
	}
	rec.WeightSHA256 = model.WeightSHA256
	rec.ParamCount = model.ParamCount
	rec.EstRAMKiB = model.EstRAMKiB

	if _, err := PlaceStack(model.Stack, cell.Backend); err != nil {
		rec.Status = ClassifyError(err)
		rec.Note = "place: " + err.Error()
		return rec
	}

	warmup := prof.BenchWarmup
	if warmup < 1 {
		warmup = 2
	}
	iters := prof.BenchIters
	if iters < 3 {
		iters = 5
	}

	// Warmup forward
	for i := 0; i < warmup; i++ {
		if _, _, err := parallel.ForwardStack(model.Stack, model.Input); err != nil {
			rec.Status = ClassifyError(err)
			rec.Note = "fwd warmup: " + err.Error()
			return rec
		}
	}

	// Timed forward iterations
	fwdMs := make([]float64, 0, iters)
	var fwdSum float64
	for i := 0; i < iters; i++ {
		t0 := time.Now()
		if _, _, err := parallel.ForwardStack(model.Stack, model.Input); err != nil {
			rec.Status = ClassifyError(err)
			rec.Note = "fwd: " + err.Error()
			return rec
		}
		dtMs := float64(time.Since(t0).Nanoseconds()) / 1e6
		fwdMs = append(fwdMs, dtMs)
		fwdSum += dtMs
	}
	sort.Float64s(fwdMs)
	rec.FwdP50Ms = percentile(fwdMs, 0.50)
	rec.FwdP95Ms = percentile(fwdMs, 0.95)
	rec.FwdMeanMs = fwdSum / float64(len(fwdMs))
	if rec.FwdMeanMs > 0 {
		rec.FwdSamplesPerSec = float64(model.Preset.BatchSize) / (rec.FwdMeanMs / 1000.0)
	}

	// Timed training iterations
	trainMs := make([]float64, 0, iters)
	var trainSum float64
	for i := 0; i < iters; i++ {
		t0 := time.Now()
		if _, err := parallel.TrainStackMSE(model.Stack, model.Input, model.Target, cell.TrainMode, 1e-3); err != nil {
			rec.Status = ClassifyError(err)
			rec.Note = "train: " + err.Error()
			return rec
		}
		dtMs := float64(time.Since(t0).Nanoseconds()) / 1e6
		trainMs = append(trainMs, dtMs)
		trainSum += dtMs
	}
	sort.Float64s(trainMs)
	rec.TrainP50Ms = percentile(trainMs, 0.50)
	rec.TrainMeanMs = trainSum / float64(len(trainMs))
	if rec.TrainMeanMs > 0 {
		rec.TrainStepsPerSec = 1000.0 / rec.TrainMeanMs
	}

	runtime.ReadMemStats(&mAfter)
	if mAfter.Alloc > mBefore.Alloc {
		rec.HeapDeltaKiB = float64(mAfter.Alloc-mBefore.Alloc) / 1024.0
	}

	rec.Status = ledger.StatusPass
	return rec
}

func percentile(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	idx := int(float64(len(sorted)-1) * p)
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}
