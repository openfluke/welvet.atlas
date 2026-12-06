# Welvet Atlas — Lucy / LPD Benchmark Report

Live-fit (`Score = Thru × Avail × Acc / 10,000`) and Memory Density (`LPD = Q × Shrink`, `0` if `RelAcc < 70%`) computed via `github.com/openfluke/welvet/lucy.BuildLPD`.

- **Total evaluated cells:** 6
- **Gold cells** (all 3 pillars ≥80%, RAM ≤20% of Acc champ): **0**
- **Trap cells** (small RAM, Acc keep <70%): **0**

| Rank | Device/Backend | Size | DType | Format | Mode | Acc (%) | Thru (s/s) | Avail (%) | Score | RAM (KiB) | Q | Shrink | LPD |
|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `linux-amd64-gtx-1650-super/cpu_tiled` | tiny | float32 | none | TweenSplit | 16.7 | 9260.4 | 19.2 | 296.96 | 26.0 | 0.928 | 1.00x | **0.928** |
| 2 | `linux-amd64-gtx-1650-super/cpu_tiled` | tiny | float32 | none | StepTween | 20.8 | 7882.7 | 15.3 | 250.90 | 26.0 | 0.878 | 1.00x | **0.878** |
| 3 | `linux-amd64-gtx-1650-super/cpu_tiled` | tiny | float32 | none | StepBP | 16.7 | 7897.0 | 14.4 | 188.98 | 26.0 | 0.798 | 1.00x | **0.798** |
| 4 | `linux-amd64-gtx-1650-super/cpu_tiled` | tiny | float32 | none | Tween | 20.8 | 6044.7 | 12.3 | 155.04 | 26.0 | 0.747 | 1.00x | **0.747** |
| 5 | `linux-amd64-gtx-1650-super/cpu_tiled` | tiny | float32 | none | TweenChain | 16.7 | 6322.8 | 12.8 | 135.20 | 26.0 | 0.714 | 1.00x | **0.714** |
| 6 | `linux-amd64-gtx-1650-super/cpu_tiled` | tiny | float32 | none | NormalBP | 16.7 | 4757.7 | 16.0 | 127.22 | 26.0 | 0.700 | 1.00x | **0.700** |
