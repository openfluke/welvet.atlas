package suites

import (
	"math"
	"time"

	"github.com/openfluke/welvet/core"
	"github.com/openfluke/welvet/layers/parallel"
	"github.com/openfluke/welvet/lucy"
	"github.com/openfluke/welvet/quant"

	"github.com/openfluke/welvet.atlas/internal/ledger"
	"github.com/openfluke/welvet.atlas/internal/procgen"
)

// LPDCell is one live-fit & memory density (Lucy / LPD) evaluation cell.
type LPDCell struct {
	Backend   string
	ModelSize string
	DType     core.DType
	Format    quant.Format
	TrainMode parallel.TrainMode
	Seed      uint64
}

// Key returns the canonical ledger CellKey.
func (c LPDCell) Key() string {
	return ledger.MakeCellKey(
		"lpd",
		c.Backend,
		"mlp",
		c.ModelSize,
		c.DType.String(),
		c.Format.String(),
		TrainModeName(c.TrainMode),
		c.Seed,
	)
}

// PlanLPD builds the deterministic Lucy / LPD benchmark cells for one backend.
func PlanLPD(prof ProfileConfig, backendID string) []LPDCell {
	seed := DefaultBaseSeed
	if len(prof.Seeds) > 0 {
		seed = prof.Seeds[0]
	}
	var cells []LPDCell
	for _, size := range prof.ModelSizes {
		for _, dt := range prof.DTypes {
			for _, mode := range prof.TrainModes {
				if IsMeshMode(mode) {
					continue
				}
				cells = append(cells, LPDCell{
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
			cells = append(cells, LPDCell{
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

// RunLPDCell executes a deterministic mid-stream adaptation run (serve + adapt
// across drifting concept windows) and computes raw Lucy metrics (Acc, SoftAcc,
// Throughput, Availability, Lucy Score, RAMKiB). Relative LPD / Q / Gold / Trap
// are computed across the cohort via EnrichLPDBoard using welvet/lucy.BuildLPD.
func RunLPDCell(version, deviceID string, prof ProfileConfig, cell LPDCell) ledger.Record {
	rec := ledger.Record{
		CellKey:       cell.Key(),
		WelvetVersion: version,
		DeviceID:      deviceID,
		Suite:         "lpd",
		Backend:       cell.Backend,
		Layer:         "mlp",
		ModelSize:     cell.ModelSize,
		DType:         cell.DType.String(),
		QuantFormat:   cell.Format.String(),
		TrainMode:     TrainModeName(cell.TrainMode),
		Seed:          cell.Seed,
		Timestamp:     time.Now().UTC().Format(time.RFC3339),
	}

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

	inDim := model.Preset.Dims[0]
	numClasses := model.Preset.NumClasses
	stream := procgen.AdaptationStream(cell.Seed, prof.LPDWindows, prof.LPDSamplesPerWin, inDim, numClasses)

	var (
		inferMs  float64
		trainMs  float64
		correct  int
		softSum  float64
		total    = len(stream)
	)

	for _, sample := range stream {
		// Serve (inference)
		t0 := time.Now()
		_, out, err := parallel.ForwardStack(model.Stack, sample.Input)
		inferMs += float64(time.Since(t0).Nanoseconds()) / 1e6
		if err != nil {
			rec.Status = ClassifyError(err)
			rec.Note = "lpd infer: " + err.Error()
			return rec
		}

		predCls := argmax(out.Data)
		if predCls == sample.Class {
			correct++
		}
		if sample.Class < len(out.Data) {
			softSum += lucy.SoftAccOne(out.Data[sample.Class], 1.0)
		}

		// Adapt (online train step)
		t1 := time.Now()
		if _, err := parallel.TrainStackMSE(model.Stack, sample.Input, sample.Target, cell.TrainMode, 5e-2); err != nil {
			rec.Status = ClassifyError(err)
			rec.Note = "lpd train: " + err.Error()
			return rec
		}
		trainMs += float64(time.Since(t1).Nanoseconds()) / 1e6
	}

	acc := 100.0 * float64(correct) / float64(total)
	softAcc := 100.0 * softSum / float64(total)
	totalMs := inferMs + trainMs
	avail := 0.0
	if totalMs > 0 {
		avail = (inferMs / totalMs) * 100.0
	}
	thru := 0.0
	if totalMs > 0 {
		thru = float64(total) / (totalMs / 1000.0)
	}
	score := thru * avail * acc / 10000.0

	rec.LucyAcc = acc
	rec.LucySoftAcc = softAcc
	rec.LucyThru = thru
	rec.LucyAvail = avail
	rec.LucyScore = score
	rec.Status = ledger.StatusPass
	return rec
}

// ComputeLPDBoard feeds passing LPD ledger records into github.com/openfluke/welvet/lucy.BuildLPD
// and returns the ranked LPD board (Q, LPD, Shrink, Gold, Trap).
func ComputeLPDBoard(records []ledger.Record) lucy.LPD {
	var samples []lucy.Sample
	for _, r := range records {
		if r.Suite != "lpd" || r.Status != ledger.StatusPass {
			continue
		}
		samples = append(samples, lucy.Sample{
			Tide:   r.DeviceID + "/" + r.Backend,
			ID:     r.CellKey,
			Mode:   r.TrainMode,
			DType:  r.DType,
			Format: r.QuantFormat,
			Arch:   r.ModelSize,
			Score:  r.LucyScore,
			Soft:   r.LucySoftAcc,
			Acc:    r.LucyAcc,
			Thru:   r.LucyThru,
			Avail:  r.LucyAvail,
			RAMKiB: r.EstRAMKiB,
		})
	}
	return lucy.BuildLPD(samples)
}

func argmax(v []float32) int {
	if len(v) == 0 {
		return -1
	}
	bestIdx := 0
	bestVal := float64(v[0])
	if math.IsNaN(bestVal) {
		bestVal = math.Inf(-1)
	}
	for i := 1; i < len(v); i++ {
		x := float64(v[i])
		if !math.IsNaN(x) && x > bestVal {
			bestVal = x
			bestIdx = i
		}
	}
	return bestIdx
}
