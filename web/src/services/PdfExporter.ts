import { AtlasSnapshot } from '../models/AtlasData';

/**
 * OOP report exporter for academic paper PDF printing and raw dataset downloads.
 */
export class PdfExporter {
  /**
   * Triggers browser print-to-PDF using the dedicated @media print academic stylesheet.
   */
  public exportPaperPDF(documentTitle = 'Welvet_Atlas_Report'): void {
    const prevTitle = document.title;
    document.title = documentTitle;
    document.body.classList.add('atlas-print-mode');
    setTimeout(() => {
      window.print();
      document.body.classList.remove('atlas-print-mode');
      document.title = prevTitle;
    }, 100);
  }

  /**
   * Downloads the current Atlas snapshot as a formatted JSON file.
   */
  public downloadJSON(snapshot: AtlasSnapshot, filename = 'welvet_atlas_snapshot.json'): void {
    const blob = new Blob([JSON.stringify(snapshot, null, 2)], {
      type: 'application/json;charset=utf-8',
    });
    this.triggerDownload(blob, filename);
  }

  /**
   * Exports benchmark rows as a tidy CSV for LaTeX pgfplots / matplotlib.
   */
  public downloadBenchCSV(snapshot: AtlasSnapshot, filename = 'welvet_atlas_benchmarks.csv'): void {
    const header = [
      'device_id',
      'backend',
      'model_size',
      'dtype',
      'quant_format',
      'train_mode',
      'fwd_p50_ms',
      'fwd_samples_per_sec',
      'train_p50_ms',
      'train_steps_per_sec',
      'est_ram_kib',
      'weight_sha256',
    ];
    const lines = [header.join(',')];
    for (const r of snapshot.benchmarks) {
      lines.push(
        [
          r.device_id,
          r.backend,
          r.model_size,
          r.dtype,
          r.quant_format,
          r.train_mode,
          r.fwd_p50_ms,
          r.fwd_samples_per_sec,
          r.train_p50_ms,
          r.train_steps_per_sec,
          r.est_ram_kib,
          r.weight_sha256,
        ].join(',')
      );
    }
    const blob = new Blob([lines.join('\n') + '\n'], { type: 'text/csv;charset=utf-8' });
    this.triggerDownload(blob, filename);
  }

  private triggerDownload(blob: Blob, filename: string): void {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }
}
