# Welvet Atlas

**Cross-platform conformance, numerical verification, performance benchmarking, and Lucy / LPD evaluation for the [Welvet](https://github.com/openfluke/welvet) Go AI engine ecosystem.**

Welvet Atlas maps Welvet's correctness, throughput, memory density, and hardware compatibility across every backend (`cpu_tiled`, `simd`, `webgpu`, `native_cpu`, `cuda`, `metal`, `mlx`, `vulkan`, `rocm`, `opencl`, `qnn`) and physical device.

## Workflow: Clone → Fill → Commit

The Atlas ledger is **incremental and resume-safe**. On any new machine (Linux NVIDIA, Linux AMD, macOS Apple Silicon, Windows ARM64, Android, or CPU-only host):

```bash
git clone https://github.com/openfluke/welvet.atlas.git
cd welvet.atlas

# Just run it! Auto-detects host hardware, preflights native backends,
# fills in only the missing tests & benchmarks, and regenerates reports/
go run .

# Commit and push the new results/ + regenerated reports/
git add results/ reports/
git commit -m "atlas: add results for $(hostname)"
git push
```

To pull the latest published Welvet release before running:

```bash
go get github.com/openfluke/welvet@latest
go mod tidy
```

## Procedural Determinism (Zero Binary Weights)

All test layers, benchmark models (`tiny`, `small`, `medium`, `large`), and mid-stream adaptation datasets are **procedurally generated from fixed SplitMix64 seeds** (`internal/procgen`).

- No large weight blobs are stored in git.
- Every machine and backend initializes **bit-identical weights and inputs**, verified by a `weight_sha256` fingerprint recorded on every ledger row.
- Backends never silently fall back to CPU: unsupported dtypes, layers, or missing GPUs are recorded honestly as `unsupported` or `error`.

## Suites

| Suite | What it evaluates |
|---|---|
| **`conformance`** | Go `cpu_tiled` reference vs every native backend across all **23 layer types**, **34 FormatNone dtypes**, **21 packed quant formats**, and **29 Go training modes** (`max_abs_diff`, `max_rel_diff`, `mse`, `cosine_sim`, `loss_diff`). |
| **`bench`** | Identical procedurally generated models (`tiny`, `small`, `medium`, `large`) across all backends, dtypes, quant formats, and training modes — forward p50/p95/mean ms, samples/sec, training step ms, steps/sec, estimated weight RAM KiB, and heap delta. |
| **`lpd`** | Deterministic mid-stream concept-drift classification stream evaluated with `github.com/openfluke/welvet/lucy.BuildLPD` — measuring **Lucy Score**, **Acc**, **SoftAcc**, **Throughput**, **Availability**, **Q**, **Shrink**, **LPD**, **Gold**, and **Trap** across all backends and training modes. |

## Profiles

| Profile | Intended use |
|---|---|
| **`full`** *(default)* | Exhaustive single-seed cross-product: 23 layers × 34 dtypes × 29 train modes + 21 quants + all 4 model sizes (`tiny`/`small`/`medium`/`large`). |
| `250k` | Massive multi-seed (~250K permutation) sweep matching the full `w2a` Go sweep across all native backends. Supports `--shard i/N` for parallel or multi-session execution. |
| `standard` | Medium paper matrix across all 23 layers, 16 dtypes, 8 quant formats, 14 train modes, `tiny`/`small`/`medium` models. |
| `quick` | Fast smoke across core layers, key dtypes/quants, core train modes, `tiny`/`small` models (seconds). |

## Useful Flags

```bash
# Run only specific backends or suites
go run . fill --profile standard --backend cpu_tiled,simd,cuda,opencl --suite conformance,bench

# Run a shard of the 250k sweep (resumable at any time; every row flushes to JSONL)
go run . fill --profile 250k --suite conformance --shard 0/8

# Cap how many new cells run in one session
go run . fill --profile full --limit 500

# Override auto-detected device ID
go run . fill --device linux-amd64-gtx1650s

# Regenerate Markdown reports & paper_data.csv from results/ without running tests
go run . report
```

## Generated Reports (`reports/`)

- `reports/ATLAS_COVERAGE.md` — Device × Backend × Suite completion table
- `reports/HARDWARE_INDEX.md` — Contributing hardware inventory
- `reports/CONFORMANCE_REPORT.md` — Go reference vs backend numerical parity summary
- `reports/BENCHMARK_REPORT.md` — Cross-backend inference & training throughput tables
- `reports/LPD_REPORT.md` — Lucy / LPD live-fit & memory density leaderboard
- `reports/paper_data.csv` — Flat tidy CSV ready for LaTeX / matplotlib / R figures
- `reports/atlas.json` — Pre-aggregated JSON snapshot auto-synced to `web/public/atlas.json`

## Interactive Web Explorer & Paper PDF Export (`web/`)

An optional **Ionic React OOP** web app lives in `web/` (completely decoupled from the Go CLI so `go run .` stays zero-dependency):

```bash
cd web
npm install
npm run dev      # interactive charts, filters, hardware index & Export PDF button
npm run build    # static production bundle in web/dist/ (GitHub Pages ready)
```

- **Interactive charts:** Conformance stacked bars, Cross-backend throughput bars, and Lucy / LPD radar charts.
- **One-click Export PDF:** Uses a dedicated landscape `@media print` academic stylesheet that prints all sections (Hardware Index, Coverage Matrix, Conformance, Benchmarks, and LPD) in clean ink-friendly formatting.
- **CSV Download:** Export filtered benchmark data straight from the header for paper plots.
