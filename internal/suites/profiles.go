package suites

import (
	"fmt"
	"strings"

	"github.com/openfluke/welvet/core"
	"github.com/openfluke/welvet/layers/parallel"
	"github.com/openfluke/welvet/quant"

	"github.com/openfluke/welvet.atlas/internal/ledger"
	"github.com/openfluke/welvet.atlas/internal/procgen"
)

// DefaultSkeleton returns the canonical Atlas permutation axes stored once in results/skeleton.json.
func DefaultSkeleton() ledger.Skeleton {
	dtypes := make([]string, len(core.AllDTypes))
	for i, dt := range core.AllDTypes {
		dtypes[i] = dt.String()
	}
	formats := make([]string, len(quant.AllFormats))
	for i, f := range quant.AllFormats {
		formats[i] = f.String()
	}
	modes := make([]string, len(All29TrainModes))
	for i, m := range All29TrainModes {
		modes[i] = TrainModeName(m)
	}
	return ledger.Skeleton{
		Layers:     procgen.AllLayerNames,
		DTypes:     dtypes,
		Formats:    formats,
		TrainModes: modes,
		ModelSizes: procgen.PresetOrder,
		BaseSeed:   DefaultBaseSeed,
	}
}

// DefaultBaseSeed is the fixed Atlas seed so every machine generates identical weights.
const DefaultBaseSeed uint64 = 0x41544C4153313830 // "ATLAS180"

// All29TrainModes lists all 29 concrete Go training modes (IDs 1..29).
var All29TrainModes = []parallel.TrainMode{
	parallel.ModeNormalBP,
	parallel.ModeStepBP,
	parallel.ModeTween,
	parallel.ModeTweenChain,
	parallel.ModeStepTween,
	parallel.ModeStepTweenChain,
	parallel.ModeMeshBP,
	parallel.ModeMeshTween,
	parallel.ModeMeshTweenChain,
	parallel.ModeTweenSplit,
	parallel.ModeStepTweenSplit,
	parallel.ModeTweenAlt,
	parallel.ModeStepTweenAlt,
	parallel.ModeTweenSplitHeadProxy,
	parallel.ModeTweenSplitLinear,
	parallel.ModeTweenSplitFastProxy,
	parallel.ModeTweenSplitLinearCache,
	parallel.ModeTweenSplitHeadProxyAsync,
	parallel.ModeTweenSplitSparse,
	parallel.ModeMeshTweenSplit,
	parallel.ModeMeshTweenAlt,
	parallel.ModeMeshTweenSplitFastProxy,
	parallel.ModeMeshTweenSplitSparse,
	parallel.ModeStepTweenSplitHeadProxy,
	parallel.ModeStepTweenSplitLinear,
	parallel.ModeStepTweenSplitFastProxy,
	parallel.ModeStepTweenSplitLinearCache,
	parallel.ModeStepTweenSplitHeadProxyAsync,
	parallel.ModeStepTweenSplitSparse,
}

// TrainModeName returns a canonical string name for a TrainMode.
func TrainModeName(m parallel.TrainMode) string {
	s := m.String()
	if s != "" {
		return s
	}
	return fmt.Sprintf("mode_%d", int(m))
}

// IsMeshMode reports whether a TrainMode requires a 3D Grid rather than a 1D Stack.
func IsMeshMode(m parallel.TrainMode) bool {
	return strings.HasPrefix(TrainModeName(m), "Mesh")
}

// ProfileConfig controls the breadth of the conformance, bench, and LPD sweeps.
type ProfileConfig struct {
	Name              string
	Layers            []string
	DTypes            []core.DType
	QuantFormats      []quant.Format
	TrainModes        []parallel.TrainMode
	ModelSizes        []string
	Seeds             []uint64
	BenchWarmup       int
	BenchIters        int
	LPDWindows        int
	LPDSamplesPerWin  int
}

// GetProfile returns a named Atlas execution profile: quick, standard, full, or 250k.
func GetProfile(name string) (ProfileConfig, error) {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "quick":
		return ProfileConfig{
			Name:   "quick",
			Layers: []string{"dense", "rmsnorm", "layernorm", "swiglu", "softmax", "mha", "cnn1", "rnn", "residual", "parallel"},
			DTypes: []core.DType{
				core.DTypeFloat32, core.DTypeFloat16, core.DTypeBFloat16,
				core.DTypeInt8, core.DTypeInt4, core.DTypeTernary,
			},
			QuantFormats: []quant.Format{
				quant.FormatNone, quant.FormatQ8_0, quant.FormatQ4_0,
			},
			TrainModes: []parallel.TrainMode{
				parallel.ModeNormalBP,
				parallel.ModeTween,
				parallel.ModeTweenChain,
				parallel.ModeTweenSplit,
				parallel.ModeStepBP,
				parallel.ModeStepTween,
			},
			ModelSizes:       []string{"tiny", "small"},
			Seeds:            []uint64{DefaultBaseSeed},
			BenchWarmup:      2,
			BenchIters:       8,
			LPDWindows:       3,
			LPDSamplesPerWin: 8,
		}, nil

	case "standard":
		return ProfileConfig{
			Name:   "standard",
			Layers: procgen.AllLayerNames,
			DTypes: []core.DType{
				core.DTypeFloat64, core.DTypeFloat32, core.DTypeFloat16, core.DTypeBFloat16,
				core.DTypeFP8E4M3, core.DTypeFP8E5M2,
				core.DTypeInt32, core.DTypeInt16, core.DTypeInt8, core.DTypeUint8,
				core.DTypeInt4, core.DTypeFP4, core.DTypeNF4,
				core.DTypeInt2, core.DTypeTernary, core.DTypeBinary,
			},
			QuantFormats: []quant.Format{
				quant.FormatNone,
				quant.FormatQ8_0, quant.FormatQ4_0, quant.FormatQ4_K, quant.FormatQ6_K,
				quant.FormatIQ4_NL, quant.FormatTernaryPacked, quant.FormatBinaryPacked,
			},
			TrainModes: []parallel.TrainMode{
				parallel.ModeNormalBP, parallel.ModeStepBP, parallel.ModeMeshBP,
				parallel.ModeTween, parallel.ModeTweenChain,
				parallel.ModeStepTween, parallel.ModeStepTweenChain,
				parallel.ModeMeshTween, parallel.ModeMeshTweenChain,
				parallel.ModeTweenSplit, parallel.ModeTweenSplitFastProxy, parallel.ModeTweenSplitSparse,
				parallel.ModeStepTweenSplit, parallel.ModeTweenAlt,
			},
			ModelSizes:       []string{"tiny", "small", "medium"},
			Seeds:            []uint64{DefaultBaseSeed},
			BenchWarmup:      3,
			BenchIters:       20,
			LPDWindows:       4,
			LPDSamplesPerWin: 16,
		}, nil

	case "", "full":
		return ProfileConfig{
			Name:             "full",
			Layers:           procgen.AllLayerNames,
			DTypes:           core.AllDTypes,
			QuantFormats:     quant.AllFormats,
			TrainModes:       All29TrainModes,
			ModelSizes:       procgen.PresetOrder,
			Seeds:            []uint64{DefaultBaseSeed},
			BenchWarmup:      5,
			BenchIters:       30,
			LPDWindows:       6,
			LPDSamplesPerWin: 20,
		}, nil

	case "250k":
		// 23 layers x 34 dtypes x 29 train modes = 22,678 per seed;
		// across 11 deterministic seeds => ~249,458 conformance permutations + bench + LPD.
		seeds := make([]uint64, 11)
		for i := range seeds {
			seeds[i] = DefaultBaseSeed + uint64(i)*0x10001
		}
		return ProfileConfig{
			Name:             "250k",
			Layers:           procgen.AllLayerNames,
			DTypes:           core.AllDTypes,
			QuantFormats:     quant.AllFormats,
			TrainModes:       All29TrainModes,
			ModelSizes:       procgen.PresetOrder,
			Seeds:            seeds,
			BenchWarmup:      5,
			BenchIters:       30,
			LPDWindows:       8,
			LPDSamplesPerWin: 24,
		}, nil

	default:
		return ProfileConfig{}, fmt.Errorf("unknown profile %q (valid: quick, standard, full, 250k)", name)
	}
}
