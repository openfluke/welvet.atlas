import {
  AtlasFilter,
  AtlasSnapshot,
  BenchmarkRow,
  ConformanceRow,
  CoverageRow,
  LPDRow,
} from '../models/AtlasData';

export interface KPIStats {
  totalDevices: number;
  totalRecords: number;
  passRatePct: number;
  bestLPD: number;
  bestThroughput: number;
  goldCells: number;
}

export interface ThroughputPoint {
  label: string;
  backend: string;
  fwdSamplesPerSec: number;
  trainStepsPerSec: number;
  fwdP50Ms: number;
}

export interface LPDRadarPoint {
  metric: string;
  [seriesKey: string]: string | number;
}

/**
 * OOP domain store encapsulating Atlas data loading, filtering, and chart aggregation.
 */
export class AtlasStore {
  private snapshot: AtlasSnapshot;

  constructor(snapshot: AtlasSnapshot) {
    this.snapshot = snapshot;
  }

  public static async load(url = './atlas.json'): Promise<AtlasStore> {
    const res = await fetch(url, { cache: 'no-store' });
    if (!res.ok) {
      throw new Error(`Failed to load ${url} (HTTP ${res.status}). Run "go run . report" first.`);
    }
    const data = (await res.json()) as AtlasSnapshot;
    return new AtlasStore(data);
  }

  public getSnapshot(): AtlasSnapshot {
    return this.snapshot;
  }

  public getDeviceIds(): string[] {
    const set = new Set<string>();
    this.snapshot.devices.forEach((d) => set.add(d.device_id));
    this.snapshot.coverage.forEach((c) => set.add(c.device_id));
    return Array.from(set).sort();
  }

  public getBackends(): string[] {
    const set = new Set<string>();
    this.snapshot.coverage.forEach((c) => set.add(c.backend));
    return Array.from(set).sort();
  }

  public getModelSizes(): string[] {
    const set = new Set<string>();
    this.snapshot.benchmarks.forEach((b) => set.add(b.model_size));
    return Array.from(set);
  }

  public getDTypes(): string[] {
    const set = new Set<string>();
    this.snapshot.benchmarks.forEach((b) => set.add(b.dtype));
    return Array.from(set).sort();
  }

  public getKPIs(): KPIStats {
    let pass = 0;
    let total = 0;
    for (const c of this.snapshot.coverage) {
      pass += c.pass;
      total += c.total;
    }
    const bestLPD = this.snapshot.lpd.rows.reduce((m, r) => Math.max(m, r.lpd), 0);
    const bestThroughput = this.snapshot.benchmarks.reduce(
      (m, r) => Math.max(m, r.fwd_samples_per_sec),
      0
    );
    return {
      totalDevices: this.snapshot.devices.length,
      totalRecords: this.snapshot.total_records,
      passRatePct: total > 0 ? (100 * pass) / total : 0,
      bestLPD,
      bestThroughput,
      goldCells: this.snapshot.lpd.gold_count,
    };
  }

  public filterCoverage(f: AtlasFilter): CoverageRow[] {
    return this.snapshot.coverage.filter(
      (r) =>
        (f.deviceId === 'all' || r.device_id === f.deviceId) &&
        (f.backend === 'all' || r.backend === f.backend)
    );
  }

  public filterConformance(f: AtlasFilter): ConformanceRow[] {
    return this.snapshot.conformance.filter(
      (r) =>
        (f.deviceId === 'all' || r.device_id === f.deviceId) &&
        (f.backend === 'all' || r.backend === f.backend)
    );
  }

  public filterBenchmarks(f: AtlasFilter): BenchmarkRow[] {
    return this.snapshot.benchmarks.filter(
      (r) =>
        (f.deviceId === 'all' || r.device_id === f.deviceId) &&
        (f.backend === 'all' || r.backend === f.backend) &&
        (f.modelSize === 'all' || r.model_size === f.modelSize) &&
        (f.dtype === 'all' || r.dtype === f.dtype)
    );
  }

  public filterLPD(f: AtlasFilter): LPDRow[] {
    return this.snapshot.lpd.rows.filter((r) => {
      const tide = r.tide || '';
      const okDev = f.deviceId === 'all' || tide.startsWith(f.deviceId + '/');
      const okBk = f.backend === 'all' || tide.endsWith('/' + f.backend);
      const okSize = f.modelSize === 'all' || r.arch === f.modelSize;
      const okDt = f.dtype === 'all' || r.dtype === f.dtype;
      return okDev && okBk && okSize && okDt;
    });
  }

  public buildThroughputSeries(f: AtlasFilter, limit = 14): ThroughputPoint[] {
    return this.filterBenchmarks(f)
      .slice(0, limit)
      .map((r) => ({
        label: `${r.backend} · ${r.train_mode} (${r.dtype})`,
        backend: r.backend,
        fwdSamplesPerSec: Number(r.fwd_samples_per_sec.toFixed(1)),
        trainStepsPerSec: Number(r.train_steps_per_sec.toFixed(1)),
        fwdP50Ms: Number(r.fwd_p50_ms.toFixed(3)),
      }));
  }

  public buildLPDRadar(f: AtlasFilter, topN = 4): { points: LPDRadarPoint[]; keys: string[] } {
    const rows = this.filterLPD(f).slice(0, topN);
    const keys = rows.map((r, i) => `#${i + 1} ${r.mode} (${r.dtype})`);
    const metrics: Array<{ label: string; extract: (r: LPDRow) => number }> = [
      { label: 'Acc Keep %', extract: (r) => Number((r.rel_acc * 100).toFixed(1)) },
      { label: 'Thru Keep %', extract: (r) => Number((r.rel_thru * 100).toFixed(1)) },
      { label: 'Avail Keep %', extract: (r) => Number((r.rel_avail * 100).toFixed(1)) },
      { label: 'Q × 100', extract: (r) => Number((r.q * 100).toFixed(1)) },
      { label: 'LPD × 100', extract: (r) => Number(Math.min(100, r.lpd * 100).toFixed(1)) },
    ];
    const points: LPDRadarPoint[] = metrics.map((m) => {
      const pt: LPDRadarPoint = { metric: m.label };
      rows.forEach((r, i) => {
        pt[keys[i]] = m.extract(r);
      });
      return pt;
    });
    return { points, keys };
  }
}
