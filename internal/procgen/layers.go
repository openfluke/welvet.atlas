package procgen

import (
	"fmt"

	"github.com/openfluke/welvet/architecture"
	"github.com/openfluke/welvet/core"
	"github.com/openfluke/welvet/layers/cnn1"
	"github.com/openfluke/welvet/layers/cnn2"
	"github.com/openfluke/welvet/layers/cnn3"
	"github.com/openfluke/welvet/layers/convt1"
	"github.com/openfluke/welvet/layers/convt2"
	"github.com/openfluke/welvet/layers/convt3"
	"github.com/openfluke/welvet/layers/dense"
	"github.com/openfluke/welvet/layers/embedding"
	"github.com/openfluke/welvet/layers/gdn"
	"github.com/openfluke/welvet/layers/kmeans"
	"github.com/openfluke/welvet/layers/layernorm"
	"github.com/openfluke/welvet/layers/lstm"
	"github.com/openfluke/welvet/layers/mamba"
	"github.com/openfluke/welvet/layers/metacognition"
	"github.com/openfluke/welvet/layers/mha"
	"github.com/openfluke/welvet/layers/parallel"
	"github.com/openfluke/welvet/layers/residual"
	"github.com/openfluke/welvet/layers/rmsnorm"
	"github.com/openfluke/welvet/layers/rnn"
	"github.com/openfluke/welvet/layers/sequential"
	"github.com/openfluke/welvet/layers/softmax"
	"github.com/openfluke/welvet/layers/swiglu"
	"github.com/openfluke/welvet/quant"
)

// AllLayerNames lists all 23 tracked Welvet layer types.
var AllLayerNames = []string{
	"dense",
	"rmsnorm",
	"layernorm",
	"swiglu",
	"softmax",
	"embedding",
	"mha",
	"cnn1",
	"cnn2",
	"cnn3",
	"convt1",
	"convt2",
	"convt3",
	"rnn",
	"lstm",
	"sequential",
	"residual",
	"mamba",
	"stack",
	"metacognition",
	"gdn",
	"kmeans",
	"parallel",
}

// Fixture holds a procedurally generated Welvet stack + deterministic input/target.
type Fixture struct {
	LayerName    string
	Stack        *parallel.Stack
	Input        *core.Tensor[float32]
	Target       *core.Tensor[float32]
	ParamCount   int
	WeightSHA256 string
}

// BuildLayerFixture procedurally generates a single-layer (or composite) Stack
// for any of the 23 Welvet layer types using a fixed seed so every backend and
// machine evaluates the exact same weights, inputs, and targets.
func BuildLayerFixture(layerName string, dt core.DType, format quant.Format, seed uint64) (*Fixture, error) {
	rng := NewRNG(DeriveSeed(seed, "layer", layerName))
	var (
		op      any
		in      *core.Tensor[float32]
		outShape []int
		weights [][]float32
		params  int
		err     error
	)

	switch layerName {
	case "dense":
		w := rng.Xavier(8, 8)
		op, err = dense.NewConfigured(8, 8, core.ActivationTanh, dt, format, w)
		in = &core.Tensor[float32]{Shape: []int{2, 8}, Data: rng.UniformSlice(16, 0.5)}
		outShape = []int{2, 8}
		weights = [][]float32{w}
		params = len(w)

	case "rmsnorm":
		g := rng.PositiveSlice(8, 0.7, 1.3)
		op, err = rmsnorm.NewConfigured(rmsnorm.Config{Dim: 8, Eps: 1e-6}, dt, format, g)
		in = &core.Tensor[float32]{Shape: []int{2, 8}, Data: rng.UniformSlice(16, 0.8)}
		outShape = []int{2, 8}
		weights = [][]float32{g}
		params = len(g)

	case "layernorm":
		g := rng.PositiveSlice(8, 0.7, 1.3)
		b := rng.UniformSlice(8, 0.2)
		op, err = layernorm.NewConfigured(layernorm.Config{Dim: 8, Eps: 1e-5}, dt, format, g, b)
		in = &core.Tensor[float32]{Shape: []int{2, 8}, Data: rng.UniformSlice(16, 0.8)}
		outShape = []int{2, 8}
		weights = [][]float32{g, b}
		params = len(g) + len(b)

	case "swiglu":
		wG := rng.Xavier(12, 8)
		wU := rng.Xavier(12, 8)
		wD := rng.Xavier(8, 12)
		op, err = swiglu.NewConfigured(swiglu.Config{InputDim: 8, IntermediateDim: 12}, dt, format, wG, wU, wD)
		in = &core.Tensor[float32]{Shape: []int{2, 8}, Data: rng.UniformSlice(16, 0.5)}
		outShape = []int{2, 8}
		weights = [][]float32{wG, wU, wD}
		params = len(wG) + len(wU) + len(wD)

	case "softmax":
		op, err = softmax.New(softmax.Config{Dim: 8})
		in = &core.Tensor[float32]{Shape: []int{2, 8}, Data: rng.UniformSlice(16, 1.0)}
		outShape = []int{2, 8}
		params = 0

	case "embedding":
		cfg := embedding.Config{VocabSize: 16, EmbeddingDim: 8, SeqLen: 4}
		w := rng.UniformSlice(cfg.WeightCount(), 0.5)
		op, err = embedding.NewConfigured(cfg, dt, format, w)
		in = &core.Tensor[float32]{Shape: []int{2, 4}, Data: rng.TokenIndices(8, 16)}
		outShape = []int{2, 4, 8}
		weights = [][]float32{w}
		params = len(w)

	case "mha":
		cfg := mha.Config{DModel: 8, NumHeads: 2, NumKVHeads: 2, HeadDim: 4, MaxSeqLen: 16}
		wQ := rng.Xavier(8, 8)
		wK := rng.Xavier(8, 8)
		wV := rng.Xavier(8, 8)
		wO := rng.Xavier(8, 8)
		op, err = mha.NewConfigured(cfg, dt, format, wQ, wK, wV, wO)
		in = &core.Tensor[float32]{Shape: []int{1, 4, 8}, Data: rng.UniformSlice(32, 0.4)}
		outShape = []int{1, 4, 8}
		weights = [][]float32{wQ, wK, wV, wO}
		params = len(wQ) + len(wK) + len(wV) + len(wO)

	case "cnn1":
		cfg := cnn1.Config{InChannels: 2, Filters: 3, SeqLen: 6, Kernel: 3, Stride: 1, Padding: 0, Activation: core.ActivationReLU}
		w := rng.UniformSlice(cfg.Filters*cfg.InChannels*cfg.Kernel, 0.35)
		op, err = cnn1.NewConfigured(cfg, dt, format, w)
		in = &core.Tensor[float32]{Shape: []int{1, 2, 6}, Data: rng.UniformSlice(12, 0.5)}
		outShape = []int{1, 3, 4}
		weights = [][]float32{w}
		params = len(w)

	case "cnn2":
		cfg := cnn2.Config{InChannels: 2, Filters: 2, Height: 4, Width: 4, Kernel: 3, Stride: 1, Padding: 0, Activation: core.ActivationReLU}
		w := rng.UniformSlice(cfg.Filters*cfg.InChannels*cfg.Kernel*cfg.Kernel, 0.3)
		op, err = cnn2.NewConfigured(cfg, dt, format, w)
		in = &core.Tensor[float32]{Shape: []int{1, 2, 4, 4}, Data: rng.UniformSlice(32, 0.5)}
		outShape = []int{1, 2, 2, 2}
		weights = [][]float32{w}
		params = len(w)

	case "cnn3":
		cfg := cnn3.Config{InChannels: 1, Filters: 2, Depth: 3, Height: 3, Width: 3, Kernel: 2, Stride: 1, Padding: 0, Activation: core.ActivationReLU}
		w := rng.UniformSlice(cfg.Filters*cfg.InChannels*cfg.Kernel*cfg.Kernel*cfg.Kernel, 0.25)
		op, err = cnn3.NewConfigured(cfg, dt, format, w)
		in = &core.Tensor[float32]{Shape: []int{1, 1, 3, 3, 3}, Data: rng.UniformSlice(27, 0.5)}
		outShape = []int{1, 2, 2, 2, 2}
		weights = [][]float32{w}
		params = len(w)

	case "convt1":
		cfg := convt1.Config{InChannels: 2, Filters: 2, SeqLen: 4, Kernel: 3, Stride: 1, Padding: 0, Activation: core.ActivationReLU}
		w := rng.UniformSlice(cfg.Filters*cfg.InChannels*cfg.Kernel, 0.35)
		op, err = convt1.NewConfigured(cfg, dt, format, w)
		in = &core.Tensor[float32]{Shape: []int{1, 2, 4}, Data: rng.UniformSlice(8, 0.5)}
		outShape = []int{1, 2, 6}
		weights = [][]float32{w}
		params = len(w)

	case "convt2":
		cfg := convt2.Config{InChannels: 2, Filters: 2, Height: 3, Width: 3, Kernel: 2, Stride: 1, Padding: 0, Activation: core.ActivationReLU}
		w := rng.UniformSlice(cfg.Filters*cfg.InChannels*cfg.Kernel*cfg.Kernel, 0.3)
		op, err = convt2.NewConfigured(cfg, dt, format, w)
		in = &core.Tensor[float32]{Shape: []int{1, 2, 3, 3}, Data: rng.UniformSlice(18, 0.5)}
		outShape = []int{1, 2, 4, 4}
		weights = [][]float32{w}
		params = len(w)

	case "convt3":
		cfg := convt3.Config{InChannels: 1, Filters: 2, Depth: 2, Height: 2, Width: 2, Kernel: 2, Stride: 1, Padding: 0, Activation: core.ActivationReLU}
		w := rng.UniformSlice(cfg.Filters*cfg.InChannels*cfg.Kernel*cfg.Kernel*cfg.Kernel, 0.25)
		op, err = convt3.NewConfigured(cfg, dt, format, w)
		in = &core.Tensor[float32]{Shape: []int{1, 1, 2, 2, 2}, Data: rng.UniformSlice(8, 0.5)}
		outShape = []int{1, 2, 3, 3, 3}
		weights = [][]float32{w}
		params = len(w)

	case "rnn":
		cfg := rnn.Config{InputSize: 6, HiddenSize: 6, SeqLen: 4}
		w := rng.UniformSlice(cfg.WeightCount(), 0.25)
		op, err = rnn.NewConfigured(cfg, dt, format, w)
		in = &core.Tensor[float32]{Shape: []int{1, 4, 6}, Data: rng.UniformSlice(24, 0.4)}
		outShape = []int{1, 4, 6}
		weights = [][]float32{w}
		params = len(w)

	case "lstm":
		cfg := lstm.Config{InputSize: 6, HiddenSize: 6, SeqLen: 4}
		w := rng.UniformSlice(cfg.WeightCount(), 0.25)
		op, err = lstm.NewConfigured(cfg, dt, format, w)
		in = &core.Tensor[float32]{Shape: []int{1, 4, 6}, Data: rng.UniformSlice(24, 0.4)}
		outShape = []int{1, 4, 6}
		weights = [][]float32{w}
		params = len(w)

	case "sequential":
		cfg := sequential.Config{Dim: 8, Depth: 2}
		w := rng.UniformSlice(cfg.WeightCount(), 0.35)
		op, err = sequential.NewConfigured(cfg, dt, format, w)
		in = &core.Tensor[float32]{Shape: []int{2, 8}, Data: rng.UniformSlice(16, 0.5)}
		outShape = []int{2, 8}
		weights = [][]float32{w}
		params = len(w)

	case "residual":
		cfg := residual.Config{Dim: 8, Depth: 2}
		w := rng.UniformSlice(cfg.WeightCount(), 0.35)
		op, err = residual.NewConfigured(cfg, dt, format, w)
		in = &core.Tensor[float32]{Shape: []int{2, 8}, Data: rng.UniformSlice(16, 0.5)}
		outShape = []int{2, 8}
		weights = [][]float32{w}
		params = len(w)

	case "mamba":
		cfg := mamba.Config{DModel: 8, DState: 4, Expand: 2, SeqLen: 4}
		inner := cfg.DModel * cfg.Expand
		wIn := rng.Xavier(2*inner, cfg.DModel)
		wOut := rng.Xavier(cfg.DModel, inner)
		aLog := rng.UniformSlice(inner, 0.2)
		dSkip := rng.PositiveSlice(inner, 0.5, 1.5)
		op, err = mamba.NewConfigured(cfg, dt, format, wIn, wOut, aLog, dSkip)
		in = &core.Tensor[float32]{Shape: []int{1, 4, 8}, Data: rng.UniformSlice(32, 0.4)}
		outShape = []int{1, 4, 8}
		weights = [][]float32{wIn, wOut, aLog, dSkip}
		params = len(wIn) + len(wOut) + len(aLog) + len(dSkip)

	case "stack":
		w1 := rng.Xavier(8, 8)
		w2 := rng.Xavier(8, 8)
		d1, e1 := dense.NewConfigured(8, 8, core.ActivationTanh, dt, format, w1)
		if e1 != nil {
			return nil, e1
		}
		d2, e2 := dense.NewConfigured(8, 8, core.ActivationLinear, dt, format, w2)
		if e2 != nil {
			return nil, e2
		}
		s, e3 := parallel.NewStack(d1, d2)
		if e3 != nil {
			return nil, e3
		}
		in = &core.Tensor[float32]{Shape: []int{2, 8}, Data: rng.UniformSlice(16, 0.5)}
		tgt := &core.Tensor[float32]{Shape: []int{2, 8}, Data: rng.UniformSlice(16, 0.5)}
		return &Fixture{
			LayerName:    layerName,
			Stack:        s,
			Input:        in,
			Target:       tgt,
			ParamCount:   len(w1) + len(w2),
			WeightSHA256: HashFloat32s(w1, w2),
		}, nil

	case "metacognition":
		cfg := metacognition.Config{Dim: 8}
		w := rng.Xavier(8, 8)
		op, err = metacognition.NewConfigured(cfg, dt, format, w)
		in = &core.Tensor[float32]{Shape: []int{2, 8}, Data: rng.UniformSlice(16, 0.5)}
		outShape = []int{2, 8}
		weights = [][]float32{w}
		params = len(w)

	case "gdn":
		// GDN is Float32-only in Go Welvet.
		cfg := gdn.Config{HiddenSize: 8, NumKeyHeads: 2, NumValueHeads: 2, KeyHeadDim: 4, ValueHeadDim: 4, ConvKernel: 2, Eps: 1e-6}
		keyDim := cfg.NumKeyHeads * cfg.KeyHeadDim
		valDim := cfg.NumValueHeads * cfg.ValueHeadDim
		convDim := keyDim*2 + valDim
		inQKV := rng.Xavier(convDim, cfg.HiddenSize)
		inZ := rng.Xavier(valDim, cfg.HiddenSize)
		inB := rng.Xavier(cfg.NumValueHeads, cfg.HiddenSize)
		inA := rng.Xavier(cfg.NumValueHeads, cfg.HiddenSize)
		outW := rng.Xavier(cfg.HiddenSize, valDim)
		convW := rng.UniformSlice(convDim*cfg.ConvKernel, 0.2)
		aLog := rng.UniformSlice(cfg.NumValueHeads, 0.2)
		dtBias := rng.UniformSlice(cfg.NumValueHeads, 0.1)
		gamma := rng.PositiveSlice(cfg.ValueHeadDim, 0.8, 1.2)
		op, err = gdn.NewConfigured(cfg, inQKV, inZ, inB, inA, outW, convW, aLog, dtBias, gamma)
		in = &core.Tensor[float32]{Shape: []int{1, 4, 8}, Data: rng.UniformSlice(32, 0.4)}
		outShape = []int{1, 4, 8}
		weights = [][]float32{inQKV, inZ, inB, inA, outW, convW, aLog, dtBias, gamma}
		for _, sl := range weights {
			params += len(sl)
		}

	case "kmeans":
		cfg := kmeans.Config{NumClusters: 4, FeatureDim: 8, Temperature: 1.0}
		w := rng.UniformSlice(cfg.NumClusters*cfg.FeatureDim, 0.5)
		op, err = kmeans.NewConfigured(cfg, dt, format, w)
		in = &core.Tensor[float32]{Shape: []int{2, 8}, Data: rng.UniformSlice(16, 0.5)}
		outShape = []int{2, 4}
		weights = [][]float32{w}
		params = len(w)

	case "parallel":
		cfg := parallel.Config{Dim: 8, OutFeat: 8, Branches: 2, Combine: parallel.CombineAdd}
		w := rng.UniformSlice(2*8*8, 0.35)
		op, err = parallel.NewConfigured(cfg, dt, format, w, nil)
		in = &core.Tensor[float32]{Shape: []int{2, 8}, Data: rng.UniformSlice(16, 0.5)}
		outShape = []int{2, 8}
		weights = [][]float32{w}
		params = len(w)

	default:
		return nil, fmt.Errorf("procgen: unknown layer %q", layerName)
	}

	if err != nil {
		return nil, fmt.Errorf("procgen %s (%s/%s): %w", layerName, dt, format, err)
	}

	s, err := parallel.NewStack(op)
	if err != nil {
		return nil, fmt.Errorf("procgen stack %s: %w", layerName, err)
	}

	outLen := 1
	for _, d := range outShape {
		outLen *= d
	}
	tgt := &core.Tensor[float32]{Shape: outShape, Data: rng.UniformSlice(outLen, 0.5)}

	return &Fixture{
		LayerName:    layerName,
		Stack:        s,
		Input:        in,
		Target:       tgt,
		ParamCount:   params,
		WeightSHA256: HashFloat32s(weights...),
	}, nil
}

// BuildMeshGrid creates a deterministic 3-cell volumetric Grid for Mesh* training modes.
func BuildMeshGrid(dim int, dt core.DType, format quant.Format, seed uint64) (*architecture.Grid, *core.Tensor[float32], *core.Tensor[float32], string, error) {
	if dim < 4 {
		dim = 8
	}
	rng := NewRNG(DeriveSeed(seed, "mesh-grid", dt.String()))
	g := architecture.NewGrid(1, 1, 3, 1)
	var allW [][]float32
	for x := 0; x < 3; x++ {
		act := core.ActivationTanh
		if x == 2 {
			act = core.ActivationLinear
		}
		w := rng.Xavier(dim, dim)
		allW = append(allW, w)
		l, err := dense.NewConfigured(dim, dim, act, dt, format, w)
		if err != nil {
			return nil, nil, nil, "", err
		}
		if err := g.BindOp(0, 0, x, 0, l.Core, l); err != nil {
			return nil, nil, nil, "", err
		}
	}
	in := &core.Tensor[float32]{Shape: []int{1, dim}, Data: rng.UniformSlice(dim, 0.5)}
	tgt := &core.Tensor[float32]{Shape: []int{1, dim}, Data: rng.UniformSlice(dim, 0.5)}
	return g, in, tgt, HashFloat32s(allW...), nil
}
