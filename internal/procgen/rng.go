package procgen

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"math"
)

// RNG is a deterministic SplitMix64 PRNG.
// Using SplitMix64 directly guarantees bit-identical weights and inputs
// across all Go versions, operating systems, and CPU architectures.
type RNG struct {
	state uint64
}

// NewRNG returns a deterministic PRNG initialized from seed.
func NewRNG(seed uint64) *RNG {
	if seed == 0 {
		seed = 0x9e3779b97f4a7c15
	}
	return &RNG{state: seed}
}

// NextUint64 advances the generator by one step.
func (r *RNG) NextUint64() uint64 {
	r.state += 0x9e3779b97f4a7c15
	z := r.state
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

// Float64 returns a uniform value in [0, 1).
func (r *RNG) Float64() float64 {
	return float64(r.NextUint64()>>11) * (1.0 / (1 << 53))
}

// SignedFloat32 returns a uniform value in [-scale, +scale].
func (r *RNG) SignedFloat32(scale float64) float32 {
	return float32((r.Float64()*2.0 - 1.0) * scale)
}

// UniformSlice generates n float32 values in [-scale, +scale].
func (r *RNG) UniformSlice(n int, scale float64) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = r.SignedFloat32(scale)
	}
	return out
}

// PositiveSlice generates n float32 values in [lo, hi].
func (r *RNG) PositiveSlice(n int, lo, hi float64) []float32 {
	out := make([]float32, n)
	span := hi - lo
	for i := range out {
		out[i] = float32(lo + r.Float64()*span)
	}
	return out
}

// Xavier generates a row-major [rows x cols] weight matrix with Xavier uniform scaling.
func (r *RNG) Xavier(rows, cols int) []float32 {
	denom := float64(rows + cols)
	if denom < 1 {
		denom = 1
	}
	limit := math.Sqrt(6.0 / denom)
	if limit > 0.5 {
		limit = 0.5
	}
	return r.UniformSlice(rows*cols, limit)
}

// TokenIndices generates n integer token IDs stored as float32 in [0, vocab-1].
func (r *RNG) TokenIndices(n, vocab int) []float32 {
	if vocab < 1 {
		vocab = 1
	}
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(int(r.NextUint64() % uint64(vocab)))
	}
	return out
}

// HashFloat32s returns a short deterministic SHA-256 fingerprint of IEEE-754 float32 slices.
func HashFloat32s(slices ...[]float32) string {
	h := sha256.New()
	var buf [4]byte
	for _, s := range slices {
		binary.LittleEndian.PutUint32(buf[:], uint32(len(s)))
		_, _ = h.Write(buf[:])
		for _, v := range s {
			binary.LittleEndian.PutUint32(buf[:], math.Float32bits(v))
			_, _ = h.Write(buf[:])
		}
	}
	return hex.EncodeToString(h.Sum(nil))[:16]
}

// DeriveSeed mixes a base seed with string tags to get a unique deterministic sub-seed.
func DeriveSeed(base uint64, tags ...string) uint64 {
	h := sha256.New()
	var buf [8]byte
	binary.LittleEndian.PutUint64(buf[:], base)
	_, _ = h.Write(buf[:])
	for _, t := range tags {
		_, _ = h.Write([]byte(t))
		_, _ = h.Write([]byte{0})
	}
	sum := h.Sum(nil)
	return binary.LittleEndian.Uint64(sum[:8])
}
