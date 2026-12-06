package suites

import (
	"fmt"
	"math"
	"time"

	"github.com/openfluke/welvet/core"
	"github.com/openfluke/welvet/layers/parallel"
	"github.com/openfluke/welvet/quant"
	"github.com/openfluke/welvet/runtime/training"

	"github.com/openfluke/welvet.atlas/internal/ledger"
	"github.com/openfluke/welvet.atlas/internal/procgen"
)

// ConformanceCell is one planned parity check against the Go cpu_tiled reference.
type ConformanceCell struct {
	Backend   string
	Layer     string
	DType     core.DType
	Format    quant.Format
	TrainMode parallel.TrainMode
	Seed      uint64
}

// Key returns the canonical ledger CellKey.
func (c ConformanceCell) Key() string {
	return ledger.MakeCellKey(
		"conformance",
		c.Backend,
		c.Layer,
		"",
		c.DType.String(),
		c.Format.String(),
		TrainModeName(c.TrainMode),
		c.Seed,
	)
}

// PlanConformance builds the deterministic list of conformance cells for one backend.
func PlanConformance(prof ProfileConfig, backendID string) []ConformanceCell {
	var cells []ConformanceCell
	for _, seed := range prof.Seeds {
		for _, layer := range prof.Layers {
			for _, dt := range prof.DTypes {
				// GDN is Float32-only in Go Welvet; Softmax is weightless (only need Float32).
				if (layer == "gdn" || layer == "softmax") && dt != core.DTypeFloat32 {
					continue
				}
				for _, mode := range prof.TrainModes {
					cells = append(cells, ConformanceCell{
						Backend:   backendID,
						Layer:     layer,
						DType:     dt,
						Format:    quant.FormatNone,
						TrainMode: mode,
						Seed:      seed,
					})
				}
			}
			// Packed quant formats on Dense / SwiGLU / MHA / Stack / Parallel (FormatNone already covered above).
			if layer == "dense" || layer == "swiglu" || layer == "mha" || layer == "stack" || layer == "parallel" {
				for _, qf := range prof.QuantFormats {
					if qf == quant.FormatNone {
						continue
					}
					cells = append(cells, ConformanceCell{
						Backend:   backendID,
						Layer:     layer,
						DType:     core.DTypeFloat32,
						Format:    qf,
						TrainMode: parallel.ModeNormalBP,
						Seed:      seed,
					})
				}
			}
		}
	}
	return cells
}

// RunConformanceCell executes one conformance cell:
// builds identical procedurally generated Go reference and target-backend fixtures,
// runs forward + one training step, and compares outputs & loss.
func RunConformanceCell(version, deviceID string, cell ConformanceCell) ledger.Record {
	rec := ledger.Record{
		CellKey:       cell.Key(),
		WelvetVersion: version,
		DeviceID:      deviceID,
		Suite:         "conformance",
		Backend:       cell.Backend,
		Layer:         cell.Layer,
		DType:         cell.DType.String(),
		QuantFormat:   cell.Format.String(),
		TrainMode:     TrainModeName(cell.TrainMode),
		Seed:          cell.Seed,
		Timestamp:     time.Now().UTC().Format(time.RFC3339),
	}

	if IsMeshMode(cell.TrainMode) {
		return runMeshConformance(rec, cell)
	}

	// 1. Build Go cpu_tiled reference fixture.
	refFix, err := procgen.BuildLayerFixture(cell.Layer, cell.DType, cell.Format, cell.Seed)
	if err != nil {
		rec.Status = ClassifyError(err)
		rec.Note = "ref build: " + err.Error()
		return rec
	}
	rec.WeightSHA256 = refFix.WeightSHA256
	rec.ParamCount = refFix.ParamCount

	if _, err := PlaceStack(refFix.Stack, "cpu_tiled"); err != nil {
		rec.Status = ledger.StatusError
		rec.Note = "ref place: " + err.Error()
		return rec
	}

	_, refOut, err := parallel.ForwardStack(refFix.Stack, refFix.Input)
	if err != nil {
		rec.Status = ClassifyError(err)
		rec.Note = "ref forward: " + err.Error()
		return rec
	}
	refLoss, err := parallel.TrainStackMSE(refFix.Stack, refFix.Input, refFix.Target, cell.TrainMode, 1e-2)
	if err != nil {
		rec.Status = ClassifyError(err)
		rec.Note = "ref train: " + err.Error()
		return rec
	}
	rec.LossGo = refLoss

	// If target backend IS cpu_tiled, verify deterministic repeat against itself.
	gotFix, err := procgen.BuildLayerFixture(cell.Layer, cell.DType, cell.Format, cell.Seed)
	if err != nil {
		rec.Status = ClassifyError(err)
		rec.Note = "backend build: " + err.Error()
		return rec
	}
	if _, err := PlaceStack(gotFix.Stack, cell.Backend); err != nil {
		rec.Status = ClassifyError(err)
		rec.Note = "backend place: " + err.Error()
		return rec
	}

	_, gotOut, err := parallel.ForwardStack(gotFix.Stack, gotFix.Input)
	if err != nil {
		rec.Status = ClassifyError(err)
		rec.Note = "backend forward: " + err.Error()
		return rec
	}
	gotLoss, err := parallel.TrainStackMSE(gotFix.Stack, gotFix.Input, gotFix.Target, cell.TrainMode, 1e-2)
	if err != nil {
		rec.Status = ClassifyError(err)
		rec.Note = "backend train: " + err.Error()
		return rec
	}
	rec.LossBackend = gotLoss
	rec.LossDiff = math.Abs(refLoss - gotLoss)

	maxAbs, maxRel, mse, cosSim, cmpErr := CompareTensors(refOut, gotOut)
	if cmpErr != nil {
		rec.Status = ledger.StatusFail
		rec.Note = cmpErr.Error()
		return rec
	}
	rec.MaxAbsDiff = maxAbs
	rec.MaxRelDiff = maxRel
	rec.MSE = mse
	rec.CosineSim = cosSim

	// Tolerance accounts for FP32 GPU / low-bit quant rounding while catching real divergence.
	tol := 1e-2
	if cell.Backend == "cpu_tiled" || cell.Backend == "simd" || cell.Backend == "native_cpu" {
		tol = 1e-3
	}
	if maxAbs <= tol && !math.IsNaN(gotLoss) && !math.IsInf(gotLoss, 0) && rec.LossDiff <= tol*(1+math.Abs(refLoss)) {
		rec.Status = ledger.StatusPass
	} else {
		rec.Status = ledger.StatusFail
		rec.Note = fmt.Sprintf("parity exceeded tol=%g (maxAbs=%g lossDiff=%g)", tol, maxAbs, rec.LossDiff)
	}
	return rec
}

func runMeshConformance(rec ledger.Record, cell ConformanceCell) ledger.Record {
	refG, in, tgt, sha, err := procgen.BuildMeshGrid(8, cell.DType, cell.Format, cell.Seed)
	if err != nil {
		rec.Status = ClassifyError(err)
		rec.Note = "mesh ref build: " + err.Error()
		return rec
	}
	rec.WeightSHA256 = sha
	rec.ParamCount = 3 * 8 * 8

	if _, err := PlaceGrid(refG, "cpu_tiled"); err != nil {
		rec.Status = ledger.StatusError
		rec.Note = "mesh ref place: " + err.Error()
		return rec
	}
	refLoss, _, err := training.StepMesh(refG, in, tgt, 2, 1e-2)
	if err != nil {
		rec.Status = ClassifyError(err)
		rec.Note = "mesh ref train: " + err.Error()
		return rec
	}
	rec.LossGo = refLoss

	gotG, gotIn, gotTgt, _, err := procgen.BuildMeshGrid(8, cell.DType, cell.Format, cell.Seed)
	if err != nil {
		rec.Status = ClassifyError(err)
		rec.Note = "mesh backend build: " + err.Error()
		return rec
	}
	if _, err := PlaceGrid(gotG, cell.Backend); err != nil {
		rec.Status = ClassifyError(err)
		rec.Note = "mesh backend place: " + err.Error()
		return rec
	}
	gotLoss, _, err := training.StepMesh(gotG, gotIn, gotTgt, 2, 1e-2)
	if err != nil {
		rec.Status = ClassifyError(err)
		rec.Note = "mesh backend train: " + err.Error()
		return rec
	}
	rec.LossBackend = gotLoss
	rec.LossDiff = math.Abs(refLoss - gotLoss)
	rec.CosineSim = 1.0
	if !math.IsNaN(gotLoss) && !math.IsInf(gotLoss, 0) && rec.LossDiff <= 1e-2*(1+math.Abs(refLoss)) {
		rec.Status = ledger.StatusPass
	} else {
		rec.Status = ledger.StatusFail
		rec.Note = fmt.Sprintf("mesh lossDiff=%g", rec.LossDiff)
	}
	return rec
}
