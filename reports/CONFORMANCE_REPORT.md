# Welvet Atlas — Numerical Conformance Report

Comparison of each backend against the Go `cpu_tiled` reference on identical procedurally generated weights.

| Device | Backend | Pass | Fail | Unsupported | Error | Worst MaxAbsDiff (Pass) | Min Cosine Sim |
|---|---|---:|---:|---:|---:|---:|---:|
| `linux-amd64-gtx-1650-super` | `cpu_tiled` | 15 | 0 | 0 | 0 | 0.000e+00 | 1.000000 |
| `linux-amd64-gtx-1650-super` | `cuda` | 4 | 0 | 0 | 0 | 0.000e+00 | 1.000000 |
| `linux-amd64-gtx-1650-super` | `opencl` | 4 | 0 | 0 | 0 | 0.000e+00 | 1.000000 |
