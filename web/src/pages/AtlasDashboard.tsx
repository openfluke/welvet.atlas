import React from 'react';
import {
  IonBadge,
  IonButton,
  IonButtons,
  IonCard,
  IonCardContent,
  IonCardHeader,
  IonCardSubtitle,
  IonCardTitle,
  IonCol,
  IonContent,
  IonGrid,
  IonHeader,
  IonIcon,
  IonLabel,
  IonPage,
  IonRow,
  IonSegment,
  IonSegmentButton,
  IonSelect,
  IonSelectOption,
  IonSpinner,
  IonTitle,
  IonToolbar,
} from '@ionic/react';
import { downloadOutline, printOutline, refreshOutline } from 'ionicons/icons';

import { ConformanceChart, LPDRadar, ThroughputChart } from '../components/PerformanceCharts';
import { AtlasFilter } from '../models/AtlasData';
import { AtlasStore } from '../services/AtlasStore';
import { PdfExporter } from '../services/PdfExporter';

type TabKey = 'overview' | 'conformance' | 'benchmarks' | 'lpd';

interface DashboardState {
  store: AtlasStore | null;
  loading: boolean;
  error: string | null;
  tab: TabKey;
  filter: AtlasFilter;
}

/**
 * OOP Ionic React page for exploring Welvet Atlas results and exporting paper PDFs.
 */
export class AtlasDashboard extends React.Component<Record<string, never>, DashboardState> {
  private readonly exporter = new PdfExporter();

  constructor(props: Record<string, never>) {
    super(props);
    this.state = {
      store: null,
      loading: true,
      error: null,
      tab: 'overview',
      filter: {
        deviceId: 'all',
        backend: 'all',
        modelSize: 'all',
        dtype: 'all',
      },
    };
  }

  public componentDidMount(): void {
    void this.loadAtlas();
  }

  private async loadAtlas(): Promise<void> {
    this.setState({ loading: true, error: null });
    try {
      const store = await AtlasStore.load('./atlas.json');
      this.setState({ store, loading: false });
    } catch (err) {
      this.setState({
        loading: false,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  private setFilter(patch: Partial<AtlasFilter>): void {
    this.setState((prev) => ({
      filter: { ...prev.filter, ...patch },
    }));
  }

  public render(): React.ReactNode {
    const { store, loading, error, tab, filter } = this.state;

    return (
      <IonPage>
        <IonHeader className="no-print">
          <IonToolbar>
            <IonTitle>
              <strong>Welvet Atlas</strong> <span className="atlas-sub">Cross-Backend Evaluation</span>
            </IonTitle>
            <IonButtons slot="end">
              <IonButton onClick={() => void this.loadAtlas()} title="Reload atlas.json">
                <IonIcon slot="icon-only" icon={refreshOutline} />
              </IonButton>
              {store && (
                <>
                  <IonButton
                    onClick={() => this.exporter.downloadBenchCSV(store.getSnapshot())}
                    title="Download CSV for paper plots"
                  >
                    <IonIcon slot="start" icon={downloadOutline} />
                    CSV
                  </IonButton>
                  <IonButton
                    fill="solid"
                    color="primary"
                    onClick={() => this.exporter.exportPaperPDF('Welvet_Atlas_Paper_Report')}
                  >
                    <IonIcon slot="start" icon={printOutline} />
                    Export PDF
                  </IonButton>
                </>
              )}
            </IonButtons>
          </IonToolbar>
        </IonHeader>

        <IonContent fullscreen className="ion-padding atlas-content">
          {loading && (
            <div className="atlas-center">
              <IonSpinner name="crescent" />
              <p>Loading Atlas ledger...</p>
            </div>
          )}

          {!loading && error && (
            <IonCard color="danger">
              <IonCardHeader>
                <IonCardTitle>Could not load atlas.json</IonCardTitle>
              </IonCardHeader>
              <IonCardContent>{error}</IonCardContent>
            </IonCard>
          )}

          {!loading && store && this.renderDashboard(store, tab, filter)}
        </IonContent>
      </IonPage>
    );
  }

  private renderDashboard(store: AtlasStore, tab: TabKey, filter: AtlasFilter): React.ReactNode {
    const snap = store.getSnapshot();
    const kpi = store.getKPIs();
    const coverage = store.filterCoverage(filter);
    const conformance = store.filterConformance(filter);
    const benchmarks = store.filterBenchmarks(filter);
    const throughputPts = store.buildThroughputSeries(filter);
    const lpdRows = store.filterLPD(filter);
    const lpdRadar = store.buildLPDRadar(filter);

    return (
      <div className="atlas-shell">
        <div className="print-only atlas-print-header">
          <h1>Welvet Atlas — Cross-Backend Conformance & Performance Report</h1>
          <p>
            Generated: {snap.generated_at} · Devices: {kpi.totalDevices} · Recorded Cells:{' '}
            {kpi.totalRecords} · Overall Pass Rate: {kpi.passRatePct.toFixed(1)}%
          </p>
        </div>

        {/* KPI Cards */}
        <IonGrid className="atlas-kpis">
          <IonRow>
            <IonCol size="6" sizeMd="3">
              <IonCard className="atlas-kpi-card">
                <IonCardHeader>
                  <IonCardSubtitle>Recorded Cells</IonCardSubtitle>
                  <IonCardTitle>{kpi.totalRecords.toLocaleString()}</IonCardTitle>
                </IonCardHeader>
              </IonCard>
            </IonCol>
            <IonCol size="6" sizeMd="3">
              <IonCard className="atlas-kpi-card">
                <IonCardHeader>
                  <IonCardSubtitle>Pass Rate</IonCardSubtitle>
                  <IonCardTitle>{kpi.passRatePct.toFixed(1)}%</IonCardTitle>
                </IonCardHeader>
              </IonCard>
            </IonCol>
            <IonCol size="6" sizeMd="3">
              <IonCard className="atlas-kpi-card">
                <IonCardHeader>
                  <IonCardSubtitle>Peak Throughput</IonCardSubtitle>
                  <IonCardTitle>{kpi.bestThroughput.toFixed(0)} s/s</IonCardTitle>
                </IonCardHeader>
              </IonCard>
            </IonCol>
            <IonCol size="6" sizeMd="3">
              <IonCard className="atlas-kpi-card">
                <IonCardHeader>
                  <IonCardSubtitle>Top Lucy LPD</IonCardSubtitle>
                  <IonCardTitle>{kpi.bestLPD.toFixed(3)}</IonCardTitle>
                </IonCardHeader>
              </IonCard>
            </IonCol>
          </IonRow>
        </IonGrid>

        {/* Controls: Tabs + Filters */}
        <div className="no-print atlas-controls">
          <IonSegment value={tab} onIonChange={(e) => this.setState({ tab: e.detail.value as TabKey })}>
            <IonSegmentButton value="overview">
              <IonLabel>Overview & Hardware</IonLabel>
            </IonSegmentButton>
            <IonSegmentButton value="conformance">
              <IonLabel>Conformance</IonLabel>
            </IonSegmentButton>
            <IonSegmentButton value="benchmarks">
              <IonLabel>Benchmarks</IonLabel>
            </IonSegmentButton>
            <IonSegmentButton value="lpd">
              <IonLabel>Lucy / LPD</IonLabel>
            </IonSegmentButton>
          </IonSegment>

          <IonGrid className="atlas-filters">
            <IonRow>
              <IonCol size="6" sizeMd="3">
                <IonSelect
                  label="Device"
                  value={filter.deviceId}
                  onIonChange={(e) => this.setFilter({ deviceId: e.detail.value })}
                >
                  <IonSelectOption value="all">All Devices</IonSelectOption>
                  {store.getDeviceIds().map((id) => (
                    <IonSelectOption key={id} value={id}>
                      {id}
                    </IonSelectOption>
                  ))}
                </IonSelect>
              </IonCol>
              <IonCol size="6" sizeMd="3">
                <IonSelect
                  label="Backend"
                  value={filter.backend}
                  onIonChange={(e) => this.setFilter({ backend: e.detail.value })}
                >
                  <IonSelectOption value="all">All Backends</IonSelectOption>
                  {store.getBackends().map((b) => (
                    <IonSelectOption key={b} value={b}>
                      {b}
                    </IonSelectOption>
                  ))}
                </IonSelect>
              </IonCol>
              <IonCol size="6" sizeMd="3">
                <IonSelect
                  label="Model Size"
                  value={filter.modelSize}
                  onIonChange={(e) => this.setFilter({ modelSize: e.detail.value })}
                >
                  <IonSelectOption value="all">All Sizes</IonSelectOption>
                  {store.getModelSizes().map((s) => (
                    <IonSelectOption key={s} value={s}>
                      {s}
                    </IonSelectOption>
                  ))}
                </IonSelect>
              </IonCol>
              <IonCol size="6" sizeMd="3">
                <IonSelect
                  label="DType"
                  value={filter.dtype}
                  onIonChange={(e) => this.setFilter({ dtype: e.detail.value })}
                >
                  <IonSelectOption value="all">All DTypes</IonSelectOption>
                  {store.getDTypes().map((d) => (
                    <IonSelectOption key={d} value={d}>
                      {d}
                    </IonSelectOption>
                  ))}
                </IonSelect>
              </IonCol>
            </IonRow>
          </IonGrid>
        </div>

        {/* Section 1: Overview & Hardware */}
        <section className={tab === 'overview' ? 'atlas-section' : 'atlas-section print-show'}>
          <IonCard>
            <IonCardHeader>
              <IonCardTitle>Hardware Index</IonCardTitle>
              <IonCardSubtitle>Physical machines contributing native Welvet Atlas results</IonCardSubtitle>
            </IonCardHeader>
            <IonCardContent className="atlas-table-wrap">
              <table className="atlas-table">
                <thead>
                  <tr>
                    <th>Device ID</th>
                    <th>OS / Arch</th>
                    <th>CPU</th>
                    <th>RAM</th>
                    <th>GPUs</th>
                    <th>Welvet</th>
                  </tr>
                </thead>
                <tbody>
                  {snap.devices.map((d) => (
                    <tr key={d.device_id}>
                      <td><code>{d.device_id}</code></td>
                      <td>{d.os}/{d.arch}</td>
                      <td>{d.cpu_model} ({d.cpu_cores}c)</td>
                      <td>{d.ram_gib.toFixed(1)} GiB</td>
                      <td>{(d.gpus || []).join(', ') || '—'}</td>
                      <td><IonBadge color="tertiary">{d.welvet_version}</IonBadge></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </IonCardContent>
          </IonCard>

          <IonCard>
            <IonCardHeader>
              <IonCardTitle>Coverage Matrix</IonCardTitle>
              <IonCardSubtitle>Recorded cells per device, backend, and suite</IonCardSubtitle>
            </IonCardHeader>
            <IonCardContent className="atlas-table-wrap">
              <table className="atlas-table">
                <thead>
                  <tr>
                    <th>Device</th>
                    <th>Backend</th>
                    <th>Suite</th>
                    <th>Pass</th>
                    <th>Fail</th>
                    <th>Unsup</th>
                    <th>Error</th>
                    <th>Total</th>
                  </tr>
                </thead>
                <tbody>
                  {coverage.map((c) => (
                    <tr key={`${c.device_id}-${c.backend}-${c.suite}`}>
                      <td><code>{c.device_id}</code></td>
                      <td><IonBadge color="primary">{c.backend}</IonBadge></td>
                      <td>{c.suite}</td>
                      <td className="num ok">{c.pass}</td>
                      <td className="num bad">{c.fail}</td>
                      <td className="num">{c.unsupported}</td>
                      <td className="num">{c.error}</td>
                      <td className="num"><strong>{c.total}</strong></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </IonCardContent>
          </IonCard>
        </section>

        {/* Section 2: Conformance */}
        <section className={tab === 'conformance' ? 'atlas-section' : 'atlas-section print-show'}>
          <IonCard>
            <IonCardHeader>
              <IonCardTitle>Numerical Conformance vs Go Reference</IonCardTitle>
              <IonCardSubtitle>Pass / Fail / Unsupported breakdown across backends</IonCardSubtitle>
            </IonCardHeader>
            <IonCardContent>
              <ConformanceChart rows={conformance} />
            </IonCardContent>
          </IonCard>
        </section>

        {/* Section 3: Benchmarks */}
        <section className={tab === 'benchmarks' ? 'atlas-section' : 'atlas-section print-show'}>
          <IonCard>
            <IonCardHeader>
              <IonCardTitle>Cross-Backend Throughput (Identical Procedural Weights)</IonCardTitle>
              <IonCardSubtitle>Forward samples/sec and training steps/sec</IonCardSubtitle>
            </IonCardHeader>
            <IonCardContent>
              <ThroughputChart points={throughputPts} />
              <div className="atlas-table-wrap" style={{ marginTop: 16 }}>
                <table className="atlas-table">
                  <thead>
                    <tr>
                      <th>Backend</th>
                      <th>Size</th>
                      <th>DType</th>
                      <th>Format</th>
                      <th>Mode</th>
                      <th>Fwd p50 (ms)</th>
                      <th>Fwd s/s</th>
                      <th>Train p50 (ms)</th>
                      <th>RAM (KiB)</th>
                      <th>Weight SHA</th>
                    </tr>
                  </thead>
                  <tbody>
                    {benchmarks.slice(0, 40).map((b, idx) => (
                      <tr key={idx}>
                        <td><IonBadge color="secondary">{b.backend}</IonBadge></td>
                        <td>{b.model_size}</td>
                        <td>{b.dtype}</td>
                        <td>{b.quant_format}</td>
                        <td>{b.train_mode}</td>
                        <td className="num">{b.fwd_p50_ms.toFixed(3)}</td>
                        <td className="num"><strong>{b.fwd_samples_per_sec.toFixed(1)}</strong></td>
                        <td className="num">{b.train_p50_ms.toFixed(3)}</td>
                        <td className="num">{b.est_ram_kib.toFixed(1)}</td>
                        <td><code>{b.weight_sha256}</code></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </IonCardContent>
          </IonCard>
        </section>

        {/* Section 4: Lucy / LPD */}
        <section className={tab === 'lpd' ? 'atlas-section' : 'atlas-section print-show'}>
          <IonCard>
            <IonCardHeader>
              <IonCardTitle>Lucy / LPD Live-Fit & Memory Density</IonCardTitle>
              <IonCardSubtitle>
                Top configurations ranked by Q × Shrink (Gold: {snap.lpd.gold_count} · Trap:{' '}
                {snap.lpd.trap_count})
              </IonCardSubtitle>
            </IonCardHeader>
            <IonCardContent>
              <LPDRadar points={lpdRadar.points} keys={lpdRadar.keys} />
              <div className="atlas-table-wrap" style={{ marginTop: 16 }}>
                <table className="atlas-table">
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>Device / Backend</th>
                      <th>Size</th>
                      <th>DType</th>
                      <th>Mode</th>
                      <th>Acc %</th>
                      <th>Thru s/s</th>
                      <th>Avail %</th>
                      <th>Score</th>
                      <th>Q</th>
                      <th>LPD</th>
                    </tr>
                  </thead>
                  <tbody>
                    {lpdRows.slice(0, 40).map((r, idx) => (
                      <tr key={r.id}>
                        <td className="num">{idx + 1}</td>
                        <td><code>{r.tide}</code></td>
                        <td>{r.arch}</td>
                        <td>{r.dtype}</td>
                        <td>{r.mode}</td>
                        <td className="num">{r.avg_accuracy.toFixed(1)}</td>
                        <td className="num">{r.throughput.toFixed(1)}</td>
                        <td className="num">{r.availability.toFixed(1)}</td>
                        <td className="num">{r.score.toFixed(1)}</td>
                        <td className="num">{r.q.toFixed(3)}</td>
                        <td className="num"><strong>{r.lpd.toFixed(3)}</strong></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </IonCardContent>
          </IonCard>
        </section>
      </div>
    );
  }
}
