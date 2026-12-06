package ledger

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/openfluke/welvet.atlas/internal/device"
)

// Status values (stored on disk as 1-char codes: P, F, U, E).
const (
	StatusPass        = "pass"
	StatusFail        = "fail"
	StatusUnsupported = "unsupported"
	StatusError       = "error"
)

// Skeleton defines the canonical permutation axes once in results/skeleton.json.
// Compact TSV rows reference these axes by integer index so 20K+ rows stay tiny.
type Skeleton struct {
	Layers     []string `json:"layers"`
	DTypes     []string `json:"dtypes"`
	Formats    []string `json:"formats"`
	TrainModes []string `json:"train_modes"`
	ModelSizes []string `json:"model_sizes"`
	BaseSeed   uint64   `json:"base_seed"`
}

// Record is the in-memory representation of one Atlas cell.
// On disk, only the compact status + performance numbers are stored (no repeated
// device_id, welvet_version, weight_sha256, or timestamps per row).
type Record struct {
	CellKey       string
	WelvetVersion string
	DeviceID      string
	Suite         string
	Backend       string
	Layer         string
	ModelSize     string
	DType         string
	QuantFormat   string
	TrainMode     string
	Seed          uint64
	ParamCount    int

	Status string
	Note   string

	// Conformance metrics vs Go reference
	MaxAbsDiff  float64
	MaxRelDiff  float64
	MSE         float64
	CosineSim   float64
	LossGo      float64
	LossBackend float64
	LossDiff    float64
	DurationMs  float64

	// Benchmark metrics
	FwdP50Ms         float64
	FwdP95Ms         float64
	FwdMeanMs        float64
	FwdSamplesPerSec float64
	TrainP50Ms       float64
	TrainMeanMs      float64
	TrainStepsPerSec float64
	EstRAMKiB        float64
	HeapDeltaKiB     float64

	// Lucy / LPD metrics
	LucyScore   float64
	LucyAcc     float64
	LucySoftAcc float64
	LucyThru    float64
	LucyAvail   float64
}

// MakeCellKey builds the canonical deterministic key for deduplication and resume.
func MakeCellKey(suite, backend, layer, modelSize, dtype, format, trainMode string, seed uint64) string {
	return fmt.Sprintf("%s|%s|%s|%s|%s|%s|%s|%d",
		suite, backend, layer, modelSize, dtype, format, trainMode, seed)
}

// Store manages the compact results/ directory tree.
type Store struct {
	Root     string
	Skeleton Skeleton

	layerIdx  map[string]int
	dtypeIdx  map[string]int
	formatIdx map[string]int
	modeIdx   map[string]int
	sizeIdx   map[string]int
}

// Open returns a Store rooted at resultsDir using the given Skeleton.
func Open(resultsDir string, skel Skeleton) *Store {
	s := &Store{
		Root:      resultsDir,
		Skeleton:  skel,
		layerIdx:  indexOf(skel.Layers),
		dtypeIdx:  indexOf(skel.DTypes),
		formatIdx: indexOf(skel.Formats),
		modeIdx:   indexOf(skel.TrainModes),
		sizeIdx:   indexOf(skel.ModelSizes),
	}
	return s
}

func indexOf(items []string) map[string]int {
	m := make(map[string]int, len(items))
	for i, v := range items {
		m[v] = i
	}
	return m
}

func nameAt(items []string, idx int) string {
	if idx >= 0 && idx < len(items) {
		return items[idx]
	}
	return fmt.Sprintf("idx_%d", idx)
}

// SaveSkeleton writes results/skeleton.json once.
func (s *Store) SaveSkeleton() error {
	if err := os.MkdirAll(s.Root, 0o755); err != nil {
		return err
	}
	b, err := json.MarshalIndent(s.Skeleton, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(s.Root, "skeleton.json"), append(b, '\n'), 0o644)
}

// SaveDeviceProfile writes results/devices/<device-id>.json.
func (s *Store) SaveDeviceProfile(p device.Profile) error {
	dir := filepath.Join(s.Root, "devices")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	b, err := json.MarshalIndent(p, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, p.DeviceID+".json"), append(b, '\n'), 0o644)
}

// LoadDeviceProfiles loads all committed device profiles from results/devices/.
func (s *Store) LoadDeviceProfiles() ([]device.Profile, error) {
	dir := filepath.Join(s.Root, "devices")
	entries, err := os.ReadDir(dir)
	if os.IsNotExist(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var out []device.Profile
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".json") {
			continue
		}
		b, err := os.ReadFile(filepath.Join(dir, e.Name()))
		if err != nil {
			continue
		}
		var p device.Profile
		if err := json.Unmarshal(b, &p); err == nil {
			out = append(out, p)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].DeviceID < out[j].DeviceID })
	return out, nil
}

// SuitePath returns results/<version>/<device-id>/<backend>/<suite>.tsv.
func (s *Store) SuitePath(version, deviceID, backend, suite string) string {
	return filepath.Join(s.Root, version, deviceID, backend, suite+".tsv")
}

// Append writes one ultra-compact TSV line immediately (crash/Ctrl+C safe).
func (s *Store) Append(rec Record) error {
	path := s.SuitePath(rec.WelvetVersion, rec.DeviceID, rec.Backend, rec.Suite)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()

	line := s.encodeRow(rec)
	_, err = f.WriteString(line + "\n")
	return err
}

func statusCode(st string) string {
	switch st {
	case StatusPass:
		return "P"
	case StatusFail:
		return "F"
	case StatusUnsupported:
		return "U"
	default:
		return "E"
	}
}

func parseStatusCode(c string) string {
	switch c {
	case "P":
		return StatusPass
	case "F":
		return StatusFail
	case "U":
		return StatusUnsupported
	default:
		return StatusError
	}
}

func fmtCompact(v float64) string {
	if v == 0 {
		return "0"
	}
	return strconv.FormatFloat(v, 'g', 4, 64)
}

func (s *Store) encodeRow(r Record) string {
	st := statusCode(r.Status)
	dtID := s.dtypeIdx[r.DType]
	fmtID := s.formatIdx[r.QuantFormat]
	modeID := s.modeIdx[r.TrainMode]

	switch r.Suite {
	case "conformance":
		lID := s.layerIdx[r.Layer]
		if r.Status != StatusPass {
			return fmt.Sprintf("%d\t%d\t%d\t%d\t%s", lID, dtID, fmtID, modeID, st)
		}
		return fmt.Sprintf("%d\t%d\t%d\t%d\t%s\t%s\t%s\t%s",
			lID, dtID, fmtID, modeID, st,
			fmtCompact(r.MaxAbsDiff), fmtCompact(r.LossDiff), fmtCompact(r.DurationMs))

	case "bench":
		szID := s.sizeIdx[r.ModelSize]
		if r.Status != StatusPass {
			return fmt.Sprintf("%d\t%d\t%d\t%d\t%s", szID, dtID, fmtID, modeID, st)
		}
		return fmt.Sprintf("%d\t%d\t%d\t%d\t%s\t%s\t%s\t%s\t%s\t%s",
			szID, dtID, fmtID, modeID, st,
			fmtCompact(r.FwdP50Ms), fmtCompact(r.FwdSamplesPerSec),
			fmtCompact(r.TrainP50Ms), fmtCompact(r.TrainStepsPerSec), fmtCompact(r.EstRAMKiB))

	case "lpd":
		szID := s.sizeIdx[r.ModelSize]
		if r.Status != StatusPass {
			return fmt.Sprintf("%d\t%d\t%d\t%d\t%s", szID, dtID, fmtID, modeID, st)
		}
		return fmt.Sprintf("%d\t%d\t%d\t%d\t%s\t%s\t%s\t%s\t%s\t%s",
			szID, dtID, fmtID, modeID, st,
			fmtCompact(r.LucyAcc), fmtCompact(r.LucyThru),
			fmtCompact(r.LucyAvail), fmtCompact(r.LucyScore), fmtCompact(r.EstRAMKiB))

	default:
		return fmt.Sprintf("0\t%d\t%d\t%d\t%s", dtID, fmtID, modeID, st)
	}
}

func (s *Store) decodeRow(version, deviceID, backend, suite, line string) (Record, bool) {
	parts := strings.Split(line, "\t")
	if len(parts) < 5 {
		return Record{}, false
	}
	id0, err0 := strconv.Atoi(parts[0])
	dtID, err1 := strconv.Atoi(parts[1])
	fmtID, err2 := strconv.Atoi(parts[2])
	modeID, err3 := strconv.Atoi(parts[3])
	if err0 != nil || err1 != nil || err2 != nil || err3 != nil {
		return Record{}, false
	}

	rec := Record{
		WelvetVersion: version,
		DeviceID:      deviceID,
		Backend:       backend,
		Suite:         suite,
		DType:         nameAt(s.Skeleton.DTypes, dtID),
		QuantFormat:   nameAt(s.Skeleton.Formats, fmtID),
		TrainMode:     nameAt(s.Skeleton.TrainModes, modeID),
		Seed:          s.Skeleton.BaseSeed,
		Status:        parseStatusCode(parts[4]),
	}

	pf := func(idx int) float64 {
		if idx >= len(parts) {
			return 0
		}
		v, _ := strconv.ParseFloat(parts[idx], 64)
		return v
	}

	switch suite {
	case "conformance":
		rec.Layer = nameAt(s.Skeleton.Layers, id0)
		rec.CellKey = MakeCellKey(suite, backend, rec.Layer, "", rec.DType, rec.QuantFormat, rec.TrainMode, rec.Seed)
		if rec.Status == StatusPass {
			rec.MaxAbsDiff = pf(5)
			rec.LossDiff = pf(6)
			rec.DurationMs = pf(7)
			rec.CosineSim = 1.0
		}
	case "bench":
		rec.Layer = "mlp"
		rec.ModelSize = nameAt(s.Skeleton.ModelSizes, id0)
		rec.CellKey = MakeCellKey(suite, backend, "mlp", rec.ModelSize, rec.DType, rec.QuantFormat, rec.TrainMode, rec.Seed)
		if rec.Status == StatusPass {
			rec.FwdP50Ms = pf(5)
			rec.FwdSamplesPerSec = pf(6)
			rec.TrainP50Ms = pf(7)
			rec.TrainStepsPerSec = pf(8)
			rec.EstRAMKiB = pf(9)
		}
	case "lpd":
		rec.Layer = "mlp"
		rec.ModelSize = nameAt(s.Skeleton.ModelSizes, id0)
		rec.CellKey = MakeCellKey(suite, backend, "mlp", rec.ModelSize, rec.DType, rec.QuantFormat, rec.TrainMode, rec.Seed)
		if rec.Status == StatusPass {
			rec.LucyAcc = pf(5)
			rec.LucyThru = pf(6)
			rec.LucyAvail = pf(7)
			rec.LucyScore = pf(8)
			rec.EstRAMKiB = pf(9)
		}
	}
	return rec, true
}

// LoadCompletedKeys reads all existing CellKeys for version + deviceID + backend + suite.
func (s *Store) LoadCompletedKeys(version, deviceID, backend, suite string) (map[string]Record, error) {
	path := s.SuitePath(version, deviceID, backend, suite)
	out := make(map[string]Record)
	f, err := os.Open(path)
	if os.IsNotExist(err) {
		return out, nil
	}
	if err != nil {
		return nil, err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if rec, ok := s.decodeRow(version, deviceID, backend, suite, line); ok {
			out[rec.CellKey] = rec
		}
	}
	return out, sc.Err()
}

// LoadAllRecords walks results/<version>/<device>/<backend>/<suite>.tsv and returns all latest records.
func (s *Store) LoadAllRecords() ([]Record, error) {
	latest := make(map[string]Record)
	err := filepath.Walk(s.Root, func(path string, info os.FileInfo, walkErr error) error {
		if walkErr != nil {
			if os.IsNotExist(walkErr) {
				return nil
			}
			return walkErr
		}
		if info.IsDir() || !strings.HasSuffix(info.Name(), ".tsv") {
			return nil
		}
		rel, err := filepath.Rel(s.Root, path)
		if err != nil {
			return nil
		}
		// Expect: <version>/<device>/<backend>/<suite>.tsv
		segs := strings.Split(filepath.ToSlash(rel), "/")
		if len(segs) != 4 {
			return nil
		}
		version, deviceID, backend := segs[0], segs[1], segs[2]
		suite := strings.TrimSuffix(segs[3], ".tsv")

		f, err := os.Open(path)
		if err != nil {
			return err
		}
		defer f.Close()
		sc := bufio.NewScanner(f)
		for sc.Scan() {
			line := strings.TrimSpace(sc.Text())
			if line == "" || strings.HasPrefix(line, "#") {
				continue
			}
			if rec, ok := s.decodeRow(version, deviceID, backend, suite, line); ok {
				k := version + "|" + deviceID + "|" + rec.CellKey
				latest[k] = rec
			}
		}
		return sc.Err()
	})
	if os.IsNotExist(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	out := make([]Record, 0, len(latest))
	for _, r := range latest {
		out = append(out, r)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].WelvetVersion != out[j].WelvetVersion {
			return out[i].WelvetVersion < out[j].WelvetVersion
		}
		if out[i].DeviceID != out[j].DeviceID {
			return out[i].DeviceID < out[j].DeviceID
		}
		return out[i].CellKey < out[j].CellKey
	})
	return out, nil
}
