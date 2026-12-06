# Welvet Atlas — Cross-Backend Benchmark Report

Standardized procedurally generated model sizes (`tiny`, `small`, `medium`, `large`) with identical weights across all backends.

| Device | Backend | Size | DType | Format | TrainMode | Fwd p50 (ms) | Fwd samples/s | Train p50 (ms) | Train steps/s | Weight RAM (KiB) | Weight SHA |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| `linux-amd64-gtx-1650-super` | `cpu_tiled` | tiny | float32 | none | StepTween | 0.047 | 81727.3 | 0.329 | 3612.3 | 26.0 | `caa45c46a6ddb2e2` |
| `linux-amd64-gtx-1650-super` | `cpu_tiled` | tiny | float32 | none | StepBP | 0.048 | 77880.9 | 0.294 | 4140.7 | 26.0 | `caa45c46a6ddb2e2` |
| `linux-amd64-gtx-1650-super` | `cpu_tiled` | tiny | float32 | none | TweenSplit | 0.050 | 77311.7 | 0.151 | 5634.6 | 26.0 | `caa45c46a6ddb2e2` |
| `linux-amd64-gtx-1650-super` | `cpu_tiled` | tiny | float32 | none | TweenChain | 0.058 | 68776.5 | 0.368 | 2701.7 | 26.0 | `caa45c46a6ddb2e2` |
| `linux-amd64-gtx-1650-super` | `cpu_tiled` | tiny | float32 | none | Tween | 0.065 | 61868.7 | 0.442 | 2069.6 | 26.0 | `caa45c46a6ddb2e2` |
| `linux-amd64-gtx-1650-super` | `cpu_tiled` | tiny | float32 | none | NormalBP | 0.068 | 53471.1 | 0.413 | 2380.9 | 26.0 | `caa45c46a6ddb2e2` |
