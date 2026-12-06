package report

import (
	"encoding/csv"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/openfluke/welvet/lucy"
	"github.com/openfluke/welvet.atlas/internal/device"
	"github.com/openfluke/welvet.atlas/internal/ledger"
	"github.com/openfluke/welvet.atlas/internal/suites"
)

// Generate rebuilds all Markdown reports and paper_data.csv under outDir from the ledger.
func Generate(store *ledger.Store, outDir string) error {
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return err
	}
	devices, err := store.LoadDeviceProfiles()
	if err != nil {
		return err
	}
	records, err := store.LoadAllRecords()
	if err != nil {
		return err
	}

	if err := writeHardwareIndex(filepath.Join(outDir, "HARDWARE_INDEX.md"), devices); err != nil {
		return err
	}
	if err := writeCoverageReport(filepath.Join(outDir, "ATLAS_COVERAGE.md"), devices, records); err != nil {
		return err
	}
	if err := writeConformanceReport(filepath.Join(outDir, "CONFORMANCE_REPORT.md"), records); err != nil {
		return err
	}
	if err := writeBenchmarkReport(filepath.Join(outDir, "BENCHMARK_REPORT.md"), records); err != nil {
		return err
	}
	if err := writeLPDReport(filepath.Join(outDir, "LPD_REPORT.md"), records); err != nil {
		return err
	}
	if err := writePaperCSV(filepath.Join(outDir, "paper_data.csv"), records); err != nil {
		return err
	}
	if err := writeAtlasJSON(filepath.Join(outDir, "atlas.json"), devices, records); err != nil {
		return err
	}
	return nil
}

func writeHardwareIndex(path string, devices []device.Profile) error {
	var b strings.Builder
	b.WriteString("# Welvet Atlas — Hardware Index\n\n")
	b.WriteString(fmt.Sprintf("_Generated: %s_\n\n", time.Now().UTC().Format(time.RFC3339)))
	if len(devices) == 0 {
		b.WriteString("No devices recorded yet. Run `go run . fill` on a host to register it.\n")
		return os.WriteFile(path, []byte(b.String()), 0o644)
	}
	b.WriteString("| Device ID | OS/Arch | CPU | Cores | RAM (GiB) | GPUs | Available Backends | Welvet |\n")
	b.WriteString("|---|---|---|---:|---:|---|---|---|\n")
	for _, d := range devices {
		gpus := strings.Join(d.GPUs, "; ")
		if gpus == "" {
			gpus = "—"
		}
		bks := strings.Join(d.AvailableBackendIDs(), ", ")
		b.WriteString(fmt.Sprintf("| `%s` | %s/%s | %s | %d | %.1f | %s | %s | %s |\n",
			d.DeviceID, d.OS, d.Arch, d.CPUModel, d.CPUCores, d.RAMGiB, gpus, bks, d.WelvetVersion))
	}
	return os.WriteFile(path, []byte(b.String()), 0o644)
}

func writeCoverageReport(path string, devices []device.Profile, records []ledger.Record) error {
	var b strings.Builder
	b.WriteString("# Welvet Atlas — Coverage Matrix\n\n")
	b.WriteString(fmt.Sprintf("_Generated: %s · Total recorded cells: **%d**_\n\n", time.Now().UTC().Format(time.RFC3339), len(records)))

	type key struct{ ver, dev, backend, suite string }
	type counts struct{ pass, fail, unsup, err int }
	agg := map[key]*counts{}
	for _, r := range records {
		k := key{r.WelvetVersion, r.DeviceID, r.Backend, r.Suite}
		c, ok := agg[k]
		if !ok {
			c = &counts{}
			agg[k] = c
		}
		switch r.Status {
		case ledger.StatusPass:
			c.pass++
		case ledger.StatusFail:
			c.fail++
		case ledger.StatusUnsupported:
			c.unsup++
		default:
			c.err++
		}
	}

	keys := make([]key, 0, len(agg))
	for k := range agg {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		if keys[i].ver != keys[j].ver {
			return keys[i].ver < keys[j].ver
		}
		if keys[i].dev != keys[j].dev {
			return keys[i].dev < keys[j].dev
		}
		if keys[i].backend != keys[j].backend {
			return keys[i].backend < keys[j].backend
		}
		return keys[i].suite < keys[j].suite
	})

	if len(keys) == 0 {
		b.WriteString("No results yet. Run `go run . fill --profile quick` to populate this machine.\n")
		return os.WriteFile(path, []byte(b.String()), 0o644)
	}

	b.WriteString("| Welvet | Device | Backend | Suite | Pass | Fail | Unsupported | Error | Total |\n")
	b.WriteString("|---|---|---|---|---:|---:|---:|---:|---:|\n")
	for _, k := range keys {
		c := agg[k]
		tot := c.pass + c.fail + c.unsup + c.err
		b.WriteString(fmt.Sprintf("| %s | `%s` | `%s` | %s | %d | %d | %d | %d | %d |\n",
			k.ver, k.dev, k.backend, k.suite, c.pass, c.fail, c.unsup, c.err, tot))
	}
	return os.WriteFile(path, []byte(b.String()), 0o644)
}

func writeConformanceReport(path string, records []ledger.Record) error {
	var b strings.Builder
	b.WriteString("# Welvet Atlas — Numerical Conformance Report\n\n")
	b.WriteString("Comparison of each backend against the Go `cpu_tiled` reference on identical procedurally generated weights.\n\n")

	type key struct{ dev, backend string }
	type stats struct {
		pass, fail, unsup, err int
		worstAbs               float64
		minCos                 float64
		hasCos                 bool
	}
	agg := map[key]*stats{}
	for _, r := range records {
		if r.Suite != "conformance" {
			continue
		}
		k := key{r.DeviceID, r.Backend}
		s, ok := agg[k]
		if !ok {
			s = &stats{minCos: 1.0}
			agg[k] = s
		}
		switch r.Status {
		case ledger.StatusPass:
			s.pass++
			if r.MaxAbsDiff > s.worstAbs {
				s.worstAbs = r.MaxAbsDiff
			}
			if r.CosineSim < s.minCos {
				s.minCos = r.CosineSim
			}
			s.hasCos = true
		case ledger.StatusFail:
			s.fail++
		case ledger.StatusUnsupported:
			s.unsup++
		default:
			s.err++
		}
	}

	if len(agg) == 0 {
		b.WriteString("No conformance records yet.\n")
		return os.WriteFile(path, []byte(b.String()), 0o644)
	}

	keys := make([]key, 0, len(agg))
	for k := range agg {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		if keys[i].dev != keys[j].dev {
			return keys[i].dev < keys[j].dev
		}
		return keys[i].backend < keys[j].backend
	})

	b.WriteString("| Device | Backend | Pass | Fail | Unsupported | Error | Worst MaxAbsDiff (Pass) | Min Cosine Sim |\n")
	b.WriteString("|---|---|---:|---:|---:|---:|---:|---:|\n")
	for _, k := range keys {
		s := agg[k]
		cosStr := "—"
		if s.hasCos {
			cosStr = fmt.Sprintf("%.6f", s.minCos)
		}
		b.WriteString(fmt.Sprintf("| `%s` | `%s` | %d | %d | %d | %d | %.3e | %s |\n",
			k.dev, k.backend, s.pass, s.fail, s.unsup, s.err, s.worstAbs, cosStr))
	}
	return os.WriteFile(path, []byte(b.String()), 0o644)
}

func writeBenchmarkReport(path string, records []ledger.Record) error {
	var b strings.Builder
	b.WriteString("# Welvet Atlas — Cross-Backend Benchmark Report\n\n")
	b.WriteString("Standardized procedurally generated model sizes (`tiny`, `small`, `medium`, `large`) with identical weights across all backends.\n\n")

	var rows []ledger.Record
	for _, r := range records {
		if r.Suite == "bench" && r.Status == ledger.StatusPass {
			rows = append(rows, r)
		}
	}
	if len(rows) == 0 {
		b.WriteString("No benchmark records yet.\n")
		return os.WriteFile(path, []byte(b.String()), 0o644)
	}

	sort.Slice(rows, func(i, j int) bool {
		if rows[i].ModelSize != rows[j].ModelSize {
			return rows[i].ModelSize < rows[j].ModelSize
		}
		if rows[i].DType != rows[j].DType {
			return rows[i].DType < rows[j].DType
		}
		return rows[i].FwdSamplesPerSec > rows[j].FwdSamplesPerSec
	})

	b.WriteString("| Device | Backend | Size | DType | Format | TrainMode | Fwd p50 (ms) | Fwd samples/s | Train p50 (ms) | Train steps/s | Weight RAM (KiB) | Weight SHA |\n")
	b.WriteString("|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|\n")
	limit := len(rows)
	if limit > 200 {
		limit = 200
	}
	for _, r := range rows[:limit] {
		b.WriteString(fmt.Sprintf("| `%s` | `%s` | %s | %s | %s | %s | %.3f | %.1f | %.3f | %.1f | %.1f | `%s` |\n",
			r.DeviceID, r.Backend, r.ModelSize, r.DType, r.QuantFormat, r.TrainMode,
			r.FwdP50Ms, r.FwdSamplesPerSec, r.TrainP50Ms, r.TrainStepsPerSec, r.EstRAMKiB, r.WeightSHA256))
	}
	if len(rows) > limit {
		b.WriteString(fmt.Sprintf("\n_Showing top %d of %d rows; see `paper_data.csv` for the complete dataset._\n", limit, len(rows)))
	}
	return os.WriteFile(path, []byte(b.String()), 0o644)
}

func writeLPDReport(path string, records []ledger.Record) error {
	var b strings.Builder
	b.WriteString("# Welvet Atlas — Lucy / LPD Benchmark Report\n\n")
	b.WriteString("Live-fit (`Score = Thru × Avail × Acc / 10,000`) and Memory Density (`LPD = Q × Shrink`, `0` if `RelAcc < 70%`) computed via `github.com/openfluke/welvet/lucy.BuildLPD`.\n\n")

	board := suites.ComputeLPDBoard(records)
	if len(board.Top) == 0 {
		b.WriteString("No LPD records yet.\n")
		return os.WriteFile(path, []byte(b.String()), 0o644)
	}

	b.WriteString(fmt.Sprintf("- **Total evaluated cells:** %d\n", board.N))
	b.WriteString(fmt.Sprintf("- **Gold cells** (all 3 pillars ≥80%%, RAM ≤20%% of Acc champ): **%d**\n", len(board.Gold)))
	b.WriteString(fmt.Sprintf("- **Trap cells** (small RAM, Acc keep <70%%): **%d**\n\n", len(board.Trap)))

	b.WriteString("| Rank | Device/Backend | Size | DType | Format | Mode | Acc (%) | Thru (s/s) | Avail (%) | Score | RAM (KiB) | Q | Shrink | LPD |\n")
	b.WriteString("|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
	limit := len(board.Top)
	if limit > 50 {
		limit = 50
	}
	for i, row := range board.Top[:limit] {
		b.WriteString(fmt.Sprintf("| %d | `%s` | %s | %s | %s | %s | %.1f | %.1f | %.1f | %.2f | %.1f | %.3f | %.2fx | **%.3f** |\n",
			i+1, row.Tide, row.Arch, row.DType, row.Format, row.Mode,
			row.Acc, row.Thru, row.Avail, row.Score, row.RAMKiB, row.Q, row.Shrink, row.LPD))
	}
	return os.WriteFile(path, []byte(b.String()), 0o644)
}

func writePaperCSV(path string, records []ledger.Record) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()

	w := csv.NewWriter(f)
	header := []string{
		"welvet_version", "device_id", "suite", "backend", "layer", "model_size",
		"dtype", "quant_format", "train_mode", "seed", "weight_sha256", "param_count",
		"status", "max_abs_diff", "max_rel_diff", "mse", "cosine_sim",
		"loss_go", "loss_backend", "loss_diff",
		"fwd_p50_ms", "fwd_p95_ms", "fwd_mean_ms", "fwd_samples_per_sec",
		"train_p50_ms", "train_mean_ms", "train_steps_per_sec",
		"est_ram_kib", "heap_delta_kib",
		"lucy_score", "lucy_acc", "lucy_soft_acc", "lucy_thru", "lucy_avail",
		"timestamp",
	}
	if err := w.Write(header); err != nil {
		return err
	}
	f64 := func(v float64) string { return strconv.FormatFloat(v, 'g', 6, 64) }
	for _, r := range records {
		row := []string{
			r.WelvetVersion, r.DeviceID, r.Suite, r.Backend, r.Layer, r.ModelSize,
			r.DType, r.QuantFormat, r.TrainMode, strconv.FormatUint(r.Seed, 10), r.WeightSHA256, strconv.Itoa(r.ParamCount),
			r.Status, f64(r.MaxAbsDiff), f64(r.MaxRelDiff), f64(r.MSE), f64(r.CosineSim),
			f64(r.LossGo), f64(r.LossBackend), f64(r.LossDiff),
			f64(r.FwdP50Ms), f64(r.FwdP95Ms), f64(r.FwdMeanMs), f64(r.FwdSamplesPerSec),
			f64(r.TrainP50Ms), f64(r.TrainMeanMs), f64(r.TrainStepsPerSec),
			f64(r.EstRAMKiB), f64(r.HeapDeltaKiB),
			f64(r.LucyScore), f64(r.LucyAcc), f64(r.LucySoftAcc), f64(r.LucyThru), f64(r.LucyAvail),
			r.Timestamp,
		}
		if err := w.Write(row); err != nil {
			return err
		}
	}
	w.Flush()
	return w.Error()
}

// AtlasSnapshot is the pre-aggregated JSON payload consumed by the Ionic React Atlas web app.
type AtlasSnapshot struct {
	GeneratedAt  string             `json:"generated_at"`
	TotalRecords int                `json:"total_records"`
	Devices      []device.Profile   `json:"devices"`
	Coverage     []CoverageRow      `json:"coverage"`
	Conformance  []ConformanceRow   `json:"conformance"`
	Benchmarks   []BenchmarkRow     `json:"benchmarks"`
	LPD          LPDSummary         `json:"lpd"`
}

type CoverageRow struct {
	WelvetVersion string `json:"welvet_version"`
	DeviceID      string `json:"device_id"`
	Backend       string `json:"backend"`
	Suite         string `json:"suite"`
	Pass          int    `json:"pass"`
	Fail          int    `json:"fail"`
	Unsupported   int    `json:"unsupported"`
	Error         int    `json:"error"`
	Total         int    `json:"total"`
}

type ConformanceRow struct {
	DeviceID     string  `json:"device_id"`
	Backend      string  `json:"backend"`
	Pass         int     `json:"pass"`
	Fail         int     `json:"fail"`
	Unsupported  int     `json:"unsupported"`
	Error        int     `json:"error"`
	WorstAbsDiff float64 `json:"worst_abs_diff"`
	MinCosineSim float64 `json:"min_cosine_sim"`
}

type BenchmarkRow struct {
	DeviceID         string  `json:"device_id"`
	Backend          string  `json:"backend"`
	ModelSize        string  `json:"model_size"`
	DType            string  `json:"dtype"`
	QuantFormat      string  `json:"quant_format"`
	TrainMode        string  `json:"train_mode"`
	FwdP50Ms         float64 `json:"fwd_p50_ms"`
	FwdSamplesPerSec float64 `json:"fwd_samples_per_sec"`
	TrainP50Ms       float64 `json:"train_p50_ms"`
	TrainStepsPerSec float64 `json:"train_steps_per_sec"`
	EstRAMKiB        float64 `json:"est_ram_kib"`
	WeightSHA256     string  `json:"weight_sha256"`
}

type LPDSummary struct {
	Total     int           `json:"total"`
	GoldCount int           `json:"gold_count"`
	TrapCount int           `json:"trap_count"`
	Rows      []lucy.LPDRow `json:"rows"`
}

func writeAtlasJSON(path string, devices []device.Profile, records []ledger.Record) error {
	// Coverage
	type covKey struct{ ver, dev, bk, suite string }
	covMap := map[covKey]*CoverageRow{}
	for _, r := range records {
		k := covKey{r.WelvetVersion, r.DeviceID, r.Backend, r.Suite}
		c, ok := covMap[k]
		if !ok {
			c = &CoverageRow{WelvetVersion: r.WelvetVersion, DeviceID: r.DeviceID, Backend: r.Backend, Suite: r.Suite}
			covMap[k] = c
		}
		switch r.Status {
		case ledger.StatusPass:
			c.Pass++
		case ledger.StatusFail:
			c.Fail++
		case ledger.StatusUnsupported:
			c.Unsupported++
		default:
			c.Error++
		}
		c.Total++
	}
	covRows := make([]CoverageRow, 0, len(covMap))
	for _, c := range covMap {
		covRows = append(covRows, *c)
	}
	sort.Slice(covRows, func(i, j int) bool {
		if covRows[i].DeviceID != covRows[j].DeviceID {
			return covRows[i].DeviceID < covRows[j].DeviceID
		}
		if covRows[i].Backend != covRows[j].Backend {
			return covRows[i].Backend < covRows[j].Backend
		}
		return covRows[i].Suite < covRows[j].Suite
	})

	// Conformance
	type confKey struct{ dev, bk string }
	confMap := map[confKey]*ConformanceRow{}
	for _, r := range records {
		if r.Suite != "conformance" {
			continue
		}
		k := confKey{r.DeviceID, r.Backend}
		c, ok := confMap[k]
		if !ok {
			c = &ConformanceRow{DeviceID: r.DeviceID, Backend: r.Backend, MinCosineSim: 1.0}
			confMap[k] = c
		}
		switch r.Status {
		case ledger.StatusPass:
			c.Pass++
			if r.MaxAbsDiff > c.WorstAbsDiff {
				c.WorstAbsDiff = r.MaxAbsDiff
			}
			if r.CosineSim < c.MinCosineSim {
				c.MinCosineSim = r.CosineSim
			}
		case ledger.StatusFail:
			c.Fail++
		case ledger.StatusUnsupported:
			c.Unsupported++
		default:
			c.Error++
		}
	}
	confRows := make([]ConformanceRow, 0, len(confMap))
	for _, c := range confMap {
		confRows = append(confRows, *c)
	}
	sort.Slice(confRows, func(i, j int) bool {
		if confRows[i].DeviceID != confRows[j].DeviceID {
			return confRows[i].DeviceID < confRows[j].DeviceID
		}
		return confRows[i].Backend < confRows[j].Backend
	})

	// Benchmarks (cap at top 1000 for snappy browser loading; full dataset is in paper_data.csv)
	var benchRows []BenchmarkRow
	for _, r := range records {
		if r.Suite == "bench" && r.Status == ledger.StatusPass {
			benchRows = append(benchRows, BenchmarkRow{
				DeviceID:         r.DeviceID,
				Backend:          r.Backend,
				ModelSize:        r.ModelSize,
				DType:            r.DType,
				QuantFormat:      r.QuantFormat,
				TrainMode:        r.TrainMode,
				FwdP50Ms:         r.FwdP50Ms,
				FwdSamplesPerSec: r.FwdSamplesPerSec,
				TrainP50Ms:       r.TrainP50Ms,
				TrainStepsPerSec: r.TrainStepsPerSec,
				EstRAMKiB:        r.EstRAMKiB,
				WeightSHA256:     r.WeightSHA256,
			})
		}
	}
	sort.Slice(benchRows, func(i, j int) bool {
		return benchRows[i].FwdSamplesPerSec > benchRows[j].FwdSamplesPerSec
	})
	if len(benchRows) > 1000 {
		benchRows = benchRows[:1000]
	}

	// LPD
	board := suites.ComputeLPDBoard(records)
	lpdRows := board.Top
	if len(lpdRows) > 250 {
		lpdRows = lpdRows[:250]
	}
	if devices == nil {
		devices = []device.Profile{}
	}
	if lpdRows == nil {
		lpdRows = []lucy.LPDRow{}
	}
	if benchRows == nil {
		benchRows = []BenchmarkRow{}
	}

	snap := AtlasSnapshot{
		GeneratedAt:  time.Now().UTC().Format(time.RFC3339),
		TotalRecords: len(records),
		Devices:      devices,
		Coverage:     covRows,
		Conformance:  confRows,
		Benchmarks:   benchRows,
		LPD: LPDSummary{
			Total:     board.N,
			GoldCount: len(board.Gold),
			TrapCount: len(board.Trap),
			Rows:      lpdRows,
		},
	}

	b, err := json.MarshalIndent(snap, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(path, append(b, '\n'), 0o644); err != nil {
		return err
	}
	// If web/ exists beside reports/, also sync into web/public/atlas.json for Vite/Ionic.
	webPublic := filepath.Join(filepath.Dir(filepath.Dir(path)), "web", "public")
	if _, err := os.Stat(filepath.Dir(webPublic)); err == nil {
		_ = os.MkdirAll(webPublic, 0o755)
		_ = os.WriteFile(filepath.Join(webPublic, "atlas.json"), append(b, '\n'), 0o644)
	}
	return nil
}
