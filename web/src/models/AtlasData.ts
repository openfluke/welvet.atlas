export interface BackendInfo {
  id: string;
  backend: number;
  available: boolean;
  routing?: string;
  note?: string;
}

export interface DeviceProfile {
  device_id: string;
  hostname?: string;
  os: string;
  arch: string;
  go_version: string;
  welvet_version: string;
  cpu_model: string;
  cpu_cores: number;
  ram_gib: number;
  gpus?: string[];
  backends: BackendInfo[];
  updated_at: string;
}

export interface CoverageRow {
  welvet_version: string;
  device_id: string;
  backend: string;
  suite: string;
  pass: number;
  fail: number;
  unsupported: number;
  error: number;
  total: number;
}

export interface ConformanceRow {
  device_id: string;
  backend: string;
  pass: number;
  fail: number;
  unsupported: number;
  error: number;
  worst_abs_diff: number;
  min_cosine_sim: number;
}

export interface BenchmarkRow {
  device_id: string;
  backend: string;
  model_size: string;
  dtype: string;
  quant_format: string;
  train_mode: string;
  fwd_p50_ms: number;
  fwd_samples_per_sec: number;
  train_p50_ms: number;
  train_steps_per_sec: number;
  est_ram_kib: number;
  weight_sha256: string;
}

export interface LPDRow {
  tide?: string;
  id: string;
  mode: string;
  dtype: string;
  format: string;
  arch: string;
  score: number;
  soft_acc: number;
  avg_accuracy: number;
  throughput: number;
  availability: number;
  ram_kib: number;
  rel_acc: number;
  rel_thru: number;
  rel_avail: number;
  q: number;
  shrink: number;
  lpd: number;
}

export interface LPDSummary {
  total: number;
  gold_count: number;
  trap_count: number;
  rows: LPDRow[];
}

export interface AtlasSnapshot {
  generated_at: string;
  total_records: number;
  devices: DeviceProfile[];
  coverage: CoverageRow[];
  conformance: ConformanceRow[];
  benchmarks: BenchmarkRow[];
  lpd: LPDSummary;
}

export interface AtlasFilter {
  deviceId: string;
  backend: string;
  modelSize: string;
  dtype: string;
}
