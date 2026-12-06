package main

import (
	"flag"
	"fmt"
	"os"
	"strconv"
	"strings"

	"github.com/openfluke/welvet/runtime/accel"

	"github.com/openfluke/welvet.atlas/internal/device"
	"github.com/openfluke/welvet.atlas/internal/ledger"
	"github.com/openfluke/welvet.atlas/internal/report"
	"github.com/openfluke/welvet.atlas/internal/suites"
)

func main() {
	defer accel.Close()

	if len(os.Args) < 2 {
		// Default zero-arg workflow: detect this host, preflight native backends,
		// and fill in any missing Atlas tests/benchmarks automatically.
		if err := cmdFill(nil); err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			os.Exit(1)
		}
		return
	}

	cmd := os.Args[1]
	args := os.Args[2:]

	// Allow flags directly on `go run . --profile standard ...` without typing `fill`.
	if strings.HasPrefix(cmd, "-") && cmd != "-h" && cmd != "--help" {
		if err := cmdFill(os.Args[1:]); err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			os.Exit(1)
		}
		return
	}

	var err error
	switch cmd {
	case "probe":
		err = cmdProbe(args)
	case "status":
		err = cmdStatus(args)
	case "fill":
		err = cmdFill(args)
	case "report":
		err = cmdReport(args)
	case "-h", "--help", "help":
		printUsage()
		return
	default:
		fmt.Fprintf(os.Stderr, "unknown command %q\n\n", cmd)
		printUsage()
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
}

func printUsage() {
	fmt.Println(`Welvet Atlas — Cross-platform conformance, benchmarking & LPD evaluation suite

Usage:
  go run . [flags]             Auto-detect host & fill in all missing tests/benchmarks (default)
  go run . <command> [flags]

Commands:
  fill     (default) Detect native host, preflight backends, run missing cells, update reports
  probe    Detect native host hardware and probe all 11 Welvet backends
  status   Show completed vs missing Atlas cells on this machine and across the ledger
  report   Regenerate Markdown reports and reports/paper_data.csv from results/

Examples:
  go run .
  go run . --profile standard
  go run . --profile 250k --suite conformance --shard 0/8
  go run . probe
  go run . status --profile standard
  go run . report`)
}

func cmdProbe(args []string) error {
	fs := flag.NewFlagSet("probe", flag.ExitOnError)
	devOverride := fs.String("device", "", "override auto-detected device ID")
	if err := fs.Parse(args); err != nil {
		return err
	}
	p := device.Detect(*devOverride)
	fmt.Printf("Device ID:      %s\n", p.DeviceID)
	fmt.Printf("OS / Arch:      %s / %s\n", p.OS, p.Arch)
	fmt.Printf("Go / Welvet:    %s / %s\n", p.GoVersion, p.WelvetVersion)
	fmt.Printf("CPU:            %s (%d logical cores)\n", p.CPUModel, p.CPUCores)
	if p.RAMGiB > 0 {
		fmt.Printf("RAM:            %.1f GiB\n", p.RAMGiB)
	}
	if len(p.GPUs) > 0 {
		fmt.Printf("GPUs:           %s\n", strings.Join(p.GPUs, "; "))
	}
	fmt.Println("\nWelvet Backends:")
	for _, b := range p.Backends {
		mark := "⬜"
		if b.Available {
			mark = "✅"
		}
		note := ""
		if b.Note != "" {
			note = " — " + b.Note
		}
		fmt.Printf("  %s %-12s%s\n", mark, b.ID, note)
	}
	return nil
}

func cmdStatus(args []string) error {
	fs := flag.NewFlagSet("status", flag.ExitOnError)
	profileName := fs.String("profile", "full", "profile to measure completion against (full|quick|standard|250k)")
	devOverride := fs.String("device", "", "override auto-detected device ID")
	resultsDir := fs.String("results", "results", "results directory")
	if err := fs.Parse(args); err != nil {
		return err
	}
	prof, err := suites.GetProfile(*profileName)
	if err != nil {
		return err
	}
	dev := device.Detect(*devOverride)
	store := ledger.Open(*resultsDir, suites.DefaultSkeleton())

	fmt.Printf("Atlas Status (profile=%s, welvet=%s, host=%s)\n\n", prof.Name, dev.WelvetVersion, dev.DeviceID)
	avail := dev.AvailableBackendIDs()
	fmt.Printf("Native available backends (%d): %s\n\n", len(avail), strings.Join(avail, ", "))

	fmt.Printf("%-12s | %-15s | %-15s | %-15s\n", "Backend", "Conformance", "Bench", "LPD")
	fmt.Println(strings.Repeat("-", 66))
	for _, bk := range avail {
		confPlan := suites.PlanConformance(prof, bk)
		benchPlan := suites.PlanBench(prof, bk)
		lpdPlan := suites.PlanLPD(prof, bk)

		confDone, _ := store.LoadCompletedKeys(dev.WelvetVersion, dev.DeviceID, bk, "conformance")
		benchDone, _ := store.LoadCompletedKeys(dev.WelvetVersion, dev.DeviceID, bk, "bench")
		lpdDone, _ := store.LoadCompletedKeys(dev.WelvetVersion, dev.DeviceID, bk, "lpd")

		cHit := countOverlap(confDone, len(confPlan), func(i int) string { return confPlan[i].Key() })
		bHit := countOverlap(benchDone, len(benchPlan), func(i int) string { return benchPlan[i].Key() })
		lHit := countOverlap(lpdDone, len(lpdPlan), func(i int) string { return lpdPlan[i].Key() })

		fmt.Printf("%-12s | %6d / %-6d | %6d / %-6d | %6d / %-6d\n",
			bk, cHit, len(confPlan), bHit, len(benchPlan), lHit, len(lpdPlan))
	}

	allDevices, _ := store.LoadDeviceProfiles()
	allRecs, _ := store.LoadAllRecords()
	fmt.Printf("\nLedger totals: %d registered device(s), %d total recorded cell(s).\n", len(allDevices), len(allRecs))
	return nil
}

func cmdFill(args []string) error {
	fs := flag.NewFlagSet("fill", flag.ExitOnError)
	profileName := fs.String("profile", "full", "sweep profile: full (default) | quick | standard | 250k")
	suiteFilter := fs.String("suite", "all", "suites to run: all | conformance | bench | lpd (comma-separated)")
	backendFilter := fs.String("backend", "all", "backends to run: all | comma-separated IDs (e.g. cpu_tiled,simd,cuda,opencl)")
	devOverride := fs.String("device", "", "override auto-detected device ID")
	shardStr := fs.String("shard", "", "optional shard i/N (e.g. 0/4) for parallel/distributed sweeps")
	limit := fs.Int("limit", 0, "optional max number of new cells to execute in this run (0 = unlimited)")
	force := fs.Bool("force", false, "re-run cells even if already present in ledger")
	resultsDir := fs.String("results", "results", "results directory")
	reportsDir := fs.String("reports", "reports", "reports output directory")
	if err := fs.Parse(args); err != nil {
		return err
	}

	prof, err := suites.GetProfile(*profileName)
	if err != nil {
		return err
	}
	shardIdx, shardTotal, err := parseShard(*shardStr)
	if err != nil {
		return err
	}

	dev := device.Detect(*devOverride)
	store := ledger.Open(*resultsDir, suites.DefaultSkeleton())
	if err := store.SaveSkeleton(); err != nil {
		return fmt.Errorf("save skeleton: %w", err)
	}
	if err := store.SaveDeviceProfile(dev); err != nil {
		return fmt.Errorf("save device profile: %w", err)
	}

	candidateBackends := resolveBackends(dev, *backendFilter)
	selectedSuites := resolveSuites(*suiteFilter)

	fmt.Printf("Welvet Atlas — auto-detected host\n")
	fmt.Printf("  Device:  %s (%s/%s, %s, %d cores, %.1f GiB RAM)\n", dev.DeviceID, dev.OS, dev.Arch, dev.CPUModel, dev.CPUCores, dev.RAMGiB)
	if len(dev.GPUs) > 0 {
		fmt.Printf("  GPUs:    %s\n", strings.Join(dev.GPUs, "; "))
	}
	fmt.Printf("  Welvet:  %s | Profile: %s | Suites: %s\n", dev.WelvetVersion, prof.Name, strings.Join(selectedSuites, ", "))

	// Preflight each candidate backend once so missing drivers (e.g. ROCm on an NVIDIA-only box)
	// are skipped cleanly instead of failing hundreds of cells.
	var selectedBackends []string
	fmt.Println("\nPreflight native backends:")
	for _, bk := range candidateBackends {
		if err := suites.PreflightBackend(bk); err != nil {
			fmt.Printf("  ⬜ %-11s skipped (%v)\n", bk, err)
			continue
		}
		fmt.Printf("  ✅ %-11s ready\n", bk)
		selectedBackends = append(selectedBackends, bk)
	}
	fmt.Println()

	executed := 0
	passed, failed, unsup, errored := 0, 0, 0, 0

	recordStat := func(rec ledger.Record) {
		switch rec.Status {
		case ledger.StatusPass:
			passed++
		case ledger.StatusFail:
			failed++
		case ledger.StatusUnsupported:
			unsup++
		default:
			errored++
		}
	}

	for _, bk := range selectedBackends {
		for _, suiteName := range selectedSuites {
			doneMap := map[string]ledger.Record{}
			if !*force {
				doneMap, err = store.LoadCompletedKeys(dev.WelvetVersion, dev.DeviceID, bk, suiteName)
				if err != nil {
					return err
				}
			}

			switch suiteName {
			case "conformance":
				plan := suites.PlanConformance(prof, bk)
				missing := 0
				for i, cell := range plan {
					if shardTotal > 1 && i%shardTotal != shardIdx {
						continue
					}
					if _, ok := doneMap[cell.Key()]; ok {
						continue
					}
					missing++
				}
				fmt.Printf("[%s / conformance] planned=%d missing=%d\n", bk, len(plan), missing)
				for i, cell := range plan {
					if shardTotal > 1 && i%shardTotal != shardIdx {
						continue
					}
					if _, ok := doneMap[cell.Key()]; ok {
						continue
					}
					if *limit > 0 && executed >= *limit {
						break
					}
					rec := suites.RunConformanceCell(dev.WelvetVersion, dev.DeviceID, cell)
					if err := store.Append(rec); err != nil {
						return err
					}
					recordStat(rec)
					executed++
					if executed%25 == 0 {
						fmt.Printf("  progress: %d executed (pass=%d fail=%d unsup=%d err=%d)\n", executed, passed, failed, unsup, errored)
					}
				}

			case "bench":
				plan := suites.PlanBench(prof, bk)
				missing := 0
				for i, cell := range plan {
					if shardTotal > 1 && i%shardTotal != shardIdx {
						continue
					}
					if _, ok := doneMap[cell.Key()]; ok {
						continue
					}
					missing++
				}
				fmt.Printf("[%s / bench] planned=%d missing=%d\n", bk, len(plan), missing)
				for i, cell := range plan {
					if shardTotal > 1 && i%shardTotal != shardIdx {
						continue
					}
					if _, ok := doneMap[cell.Key()]; ok {
						continue
					}
					if *limit > 0 && executed >= *limit {
						break
					}
					rec := suites.RunBenchCell(dev.WelvetVersion, dev.DeviceID, prof, cell)
					if err := store.Append(rec); err != nil {
						return err
					}
					recordStat(rec)
					executed++
					if executed%10 == 0 {
						fmt.Printf("  progress: %d executed (pass=%d fail=%d unsup=%d err=%d)\n", executed, passed, failed, unsup, errored)
					}
				}

			case "lpd":
				plan := suites.PlanLPD(prof, bk)
				missing := 0
				for i, cell := range plan {
					if shardTotal > 1 && i%shardTotal != shardIdx {
						continue
					}
					if _, ok := doneMap[cell.Key()]; ok {
						continue
					}
					missing++
				}
				fmt.Printf("[%s / lpd] planned=%d missing=%d\n", bk, len(plan), missing)
				for i, cell := range plan {
					if shardTotal > 1 && i%shardTotal != shardIdx {
						continue
					}
					if _, ok := doneMap[cell.Key()]; ok {
						continue
					}
					if *limit > 0 && executed >= *limit {
						break
					}
					rec := suites.RunLPDCell(dev.WelvetVersion, dev.DeviceID, prof, cell)
					if err := store.Append(rec); err != nil {
						return err
					}
					recordStat(rec)
					executed++
					if executed%10 == 0 {
						fmt.Printf("  progress: %d executed (pass=%d fail=%d unsup=%d err=%d)\n", executed, passed, failed, unsup, errored)
					}
				}
			}
			if *limit > 0 && executed >= *limit {
				break
			}
		}
		if *limit > 0 && executed >= *limit {
			break
		}
	}

	fmt.Printf("\nCompleted %d new cell(s): pass=%d fail=%d unsupported=%d error=%d\n", executed, passed, failed, unsup, errored)
	fmt.Printf("Regenerating Atlas reports in %s/...\n", *reportsDir)
	if err := report.Generate(store, *reportsDir); err != nil {
		return err
	}
	fmt.Println("Done! Review git status and commit your results/ + reports/.")
	return nil
}

func cmdReport(args []string) error {
	fs := flag.NewFlagSet("report", flag.ExitOnError)
	resultsDir := fs.String("results", "results", "results directory")
	reportsDir := fs.String("reports", "reports", "reports output directory")
	if err := fs.Parse(args); err != nil {
		return err
	}
	store := ledger.Open(*resultsDir, suites.DefaultSkeleton())
	if err := report.Generate(store, *reportsDir); err != nil {
		return err
	}
	fmt.Printf("Reports written to %s/\n", *reportsDir)
	return nil
}

func resolveBackends(dev device.Profile, filter string) []string {
	f := strings.ToLower(strings.TrimSpace(filter))
	if f == "" || f == "all" {
		return dev.AvailableBackendIDs()
	}
	var out []string
	for _, part := range strings.Split(f, ",") {
		p := strings.TrimSpace(part)
		if p != "" {
			out = append(out, p)
		}
	}
	return out
}

func resolveSuites(filter string) []string {
	f := strings.ToLower(strings.TrimSpace(filter))
	if f == "" || f == "all" {
		return []string{"conformance", "bench", "lpd"}
	}
	var out []string
	for _, part := range strings.Split(f, ",") {
		p := strings.TrimSpace(part)
		if p == "conformance" || p == "bench" || p == "lpd" {
			out = append(out, p)
		}
	}
	return out
}

func parseShard(s string) (int, int, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, 1, nil
	}
	parts := strings.Split(s, "/")
	if len(parts) != 2 {
		return 0, 0, fmt.Errorf("invalid --shard %q (expected i/N, e.g. 0/4)", s)
	}
	idx, err1 := strconv.Atoi(parts[0])
	tot, err2 := strconv.Atoi(parts[1])
	if err1 != nil || err2 != nil || tot < 1 || idx < 0 || idx >= tot {
		return 0, 0, fmt.Errorf("invalid --shard %q (need 0 <= i < N)", s)
	}
	return idx, tot, nil
}

func countOverlap(done map[string]ledger.Record, n int, keyAt func(int) string) int {
	hit := 0
	for i := 0; i < n; i++ {
		if _, ok := done[keyAt(i)]; ok {
			hit++
		}
	}
	return hit
}
