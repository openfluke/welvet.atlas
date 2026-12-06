package procgen

import (
	"fmt"

	"github.com/openfluke/welvet/core"
	"github.com/openfluke/welvet/layers/dense"
	"github.com/openfluke/welvet/layers/parallel"
	"github.com/openfluke/welvet/quant"
)

// ModelPreset defines a standardized procedural architecture for cross-backend benchmarking.
type ModelPreset struct {
	Name       string
	Dims       []int // layer widths: in -> h1 -> h2 -> out
	BatchSize  int
	NumClasses int // equals Dims[len(Dims)-1]
}

// StandardPresets defines identical model sizes for paper benchmarking across all devices.
var StandardPresets = map[string]ModelPreset{
	"tiny": {
		Name:       "tiny",
		Dims:       []int{32, 64, 64, 8},
		BatchSize:  4,
		NumClasses: 8,
	},
	"small": {
		Name:       "small",
		Dims:       []int{128, 256, 256, 16},
		BatchSize:  4,
		NumClasses: 16,
	},
	"medium": {
		Name:       "medium",
		Dims:       []int{256, 512, 512, 32},
		BatchSize:  4,
		NumClasses: 32,
	},
	"large": {
		Name:       "large",
		Dims:       []int{512, 1024, 1024, 64},
		BatchSize:  4,
		NumClasses: 64,
	},
}

// PresetOrder gives canonical small-to-large ordering.
var PresetOrder = []string{"tiny", "small", "medium", "large"}

// BuiltModel is a procedurally generated multi-layer model with verified weight fingerprint.
type BuiltModel struct {
	Preset       ModelPreset
	Stack        *parallel.Stack
	Input        *core.Tensor[float32]
	Target       *core.Tensor[float32]
	ParamCount   int
	EstRAMKiB    float64
	WeightSHA256 string
}

// BuildModel procedurally constructs a standardized MLP Stack from a fixed seed,
// dtype, and quant format. Every backend and machine gets bit-identical initial weights.
func BuildModel(presetName string, dt core.DType, format quant.Format, seed uint64) (*BuiltModel, error) {
	p, ok := StandardPresets[presetName]
	if !ok {
		return nil, fmt.Errorf("procgen: unknown model preset %q", presetName)
	}
	rng := NewRNG(DeriveSeed(seed, "model", presetName))

	children := make([]any, 0, len(p.Dims)-1)
	var allW [][]float32
	params := 0

	for i := 0; i < len(p.Dims)-1; i++ {
		inD := p.Dims[i]
		outD := p.Dims[i+1]
		act := core.ActivationTanh
		if i == len(p.Dims)-2 {
			act = core.ActivationLinear
		}
		w := rng.Xavier(outD, inD)
		allW = append(allW, w)
		params += len(w)

		l, err := dense.NewConfigured(inD, outD, act, dt, format, w)
		if err != nil {
			return nil, fmt.Errorf("procgen model %s layer %d (%s/%s): %w", presetName, i, dt, format, err)
		}
		children = append(children, l)
	}

	s, err := parallel.NewStack(children...)
	if err != nil {
		return nil, err
	}

	inDim := p.Dims[0]
	outDim := p.Dims[len(p.Dims)-1]
	in := &core.Tensor[float32]{
		Shape: []int{p.BatchSize, inDim},
		Data:  rng.UniformSlice(p.BatchSize*inDim, 0.5),
	}
	tgt := &core.Tensor[float32]{
		Shape: []int{p.BatchSize, outDim},
		Data:  rng.UniformSlice(p.BatchSize*outDim, 0.5),
	}

	return &BuiltModel{
		Preset:       p,
		Stack:        s,
		Input:        in,
		Target:       tgt,
		ParamCount:   params,
		EstRAMKiB:    estimateWeightRAMKiB(params, dt, format),
		WeightSHA256: HashFloat32s(allW...),
	}, nil
}

// estimateWeightRAMKiB estimates storage footprint of weights in KiB for LPD density scoring.
func estimateWeightRAMKiB(params int, dt core.DType, format quant.Format) float64 {
	var bitsPerElem float64
	switch format {
	case quant.FormatNone:
		bitsPerElem = float64(dt.Bits())
		if bitsPerElem <= 0 {
			bitsPerElem = 32
		}
	case quant.FormatQ8_0:
		bitsPerElem = 8.5
	case quant.FormatQ6_K:
		bitsPerElem = 6.5625
	case quant.FormatQ5_0, quant.FormatQ5_1, quant.FormatQ5_K:
		bitsPerElem = 5.5
	case quant.FormatQ4_0, quant.FormatQ4_1, quant.FormatQ4_K, quant.FormatIQ4_NL, quant.FormatIQ4_XS, quant.FormatAffinePacked:
		bitsPerElem = 4.5
	case quant.FormatQ3_K, quant.FormatIQ3_S, quant.FormatIQ3_XXS:
		bitsPerElem = 3.4
	case quant.FormatQ2_K, quant.FormatIQ2_XS, quant.FormatIQ2_XXS:
		bitsPerElem = 2.5
	case quant.FormatTernaryPacked:
		bitsPerElem = 1.58
	case quant.FormatIQ1_S, quant.FormatBinaryPacked:
		bitsPerElem = 1.125
	default:
		bitsPerElem = 32
	}
	bytes := float64(params) * bitsPerElem / 8.0
	if bytes < 1024 {
		return 1.0
	}
	return bytes / 1024.0
}
