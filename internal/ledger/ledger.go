package ledger

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/openfluke/welvet.atlas/internal/device"
)

// Status values for an Atlas cell execution.
const (
	StatusPass        = "pass"
	StatusFail        = "fail"
	StatusUnsupported = "unsupported"
	StatusError       = "error"
)

// Record is one completed Atlas evaluation cell (conformance, bench, or lpd).
type Record struct {
	CellKey       string `json:"cell_key"`
	WelvetVersion string `json:"welvet_version"`
	DeviceID      string `json:"device_id"`
	Suite         string `json:"suite"`
	Backend       string `json:"backend"`
	Layer         string `json:"layer,omitempty"`
	ModelSize     string `json:"model_size,omitempty"`
	DType         string `json:"dtype"`
	QuantFormat   string `json:"quant_format"`
	TrainMode     string `json:"train_mode,omitempty"`
	Seed          uint64 `json:"seed"`
	WeightSHA256  string `json:"weight_sha256,omitempty"`
	ParamCount    int    `json:"param_count,omitempty"`

	Status string `json:"status"`
	Note   string `json:"note,omitempty"`

	// Conformance / parity metrics vs Go cpu_tiled reference
	MaxAbsDiff  float64 `json:"max_abs_diff,omitempty"`
	MaxRelDiff  float64 `json:"max_rel_diff,omitempty"`
	MSE         float64 `json:"mse,omitempty"`
	CosineSim   float64 `json:"cosine_sim,omitempty"`
	LossGo      float64 `json:"loss_go,omitempty"`
	LossBackend float64 `json:"loss_backend,omitempty"`
	LossDiff    float64 `json:"loss_diff,omitempty"`

	// Benchmark metrics
	FwdP50Ms         float64 `json:"fwd_p50_ms,omitempty"`
	FwdP95Ms         float64 `json:"fwd_p95_ms,omitempty"`
	FwdMeanMs        float64 `json:"fwd_mean_ms,omitempty"`
	FwdSamplesPerSec float64 `json:"fwd_samples_per_sec,omitempty"`
	TrainP50Ms       float64 `json:"train_p50_ms,omitempty"`
	TrainMeanMs      float64 `json:"train_mean_ms,omitempty"`
	TrainStepsPerSec float64 `json:"train_steps_per_sec,omitempty"`
	EstRAMKiB        float64 `json:"est_ram_kib,omitempty"`
	HeapDeltaKiB     float64 `json:"heap_delta_kib,omitempty"`

	// Lucy / LPD metrics
	LucyScore   float64 `json:"lucy_score,omitempty"`
	LucyAcc     float64 `json:"lucy_acc,omitempty"`
	LucySoftAcc float64 `json:"lucy_soft_acc,omitempty"`
	LucyThru    float64 `json:"lucy_thru,omitempty"`
	LucyAvail   float64 `json:"lucy_avail,omitempty"`
	LucyQ       float64 `json:"lucy_q,omitempty"`
	LucyLPD     float64 `json:"lucy_lpd,omitempty"`
	LucyGold    bool    `json:"lucy_gold,omitempty"`
	LucyTrap    bool    `json:"lucy_trap,omitempty"`

	Timestamp string `json:"timestamp"`
}

// MakeCellKey builds the canonical deterministic key for deduplication and resume.
func MakeCellKey(suite, backend, layer, modelSize, dtype, format, trainMode string, seed uint64) string {
	return fmt.Sprintf("%s|%s|%s|%s|%s|%s|%s|%d",
		suite, backend, layer, modelSize, dtype, format, trainMode, seed)
}

// Store manages the results/ directory tree.
type Store struct {
	Root string
}

// Open returns a Store rooted at resultsDir (usually "results").
func Open(resultsDir string) *Store {
	return &Store{Root: resultsDir}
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

// SuitePath returns results/<version>/<device-id>/<backend>/<suite>.jsonl.
func (s *Store) SuitePath(version, deviceID, backend, suite string) string {
	return filepath.Join(s.Root, version, deviceID, backend, suite+".jsonl")
}

// Append writes one Record immediately to its JSONL file (crash/Ctrl+C safe).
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
	b, err := json.Marshal(rec)
	if err != nil {
		return err
	}
	_, err = f.Write(append(b, '\n'))
	return err
}

// LoadCompletedKeys reads all existing CellKeys for a given version + deviceID + backend + suite.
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
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var rec Record
		if err := json.Unmarshal([]byte(line), &rec); err == nil && rec.CellKey != "" {
			out[rec.CellKey] = rec
		}
	}
	return out, sc.Err()
}

// LoadAllRecords walks results/ and returns the latest Record per (version, device, cell_key).
func (s *Store) LoadAllRecords() ([]Record, error) {
	latest := make(map[string]Record)
	err := filepath.Walk(s.Root, func(path string, info os.FileInfo, walkErr error) error {
		if walkErr != nil {
			if os.IsNotExist(walkErr) {
				return nil
			}
			return walkErr
		}
		if info.IsDir() || !strings.HasSuffix(info.Name(), ".jsonl") {
			return nil
		}
		f, err := os.Open(path)
		if err != nil {
			return err
		}
		defer f.Close()
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
		for sc.Scan() {
			line := strings.TrimSpace(sc.Text())
			if line == "" {
				continue
			}
			var rec Record
			if err := json.Unmarshal([]byte(line), &rec); err == nil && rec.CellKey != "" {
				k := rec.WelvetVersion + "|" + rec.DeviceID + "|" + rec.CellKey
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
