import React from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ConformanceRow } from '../models/AtlasData';
import { LPDRadarPoint, ThroughputPoint } from '../services/AtlasStore';

const PALETTE = ['#38bdf8', '#a78bfa', '#34d399', '#fbbf24', '#f472b6'];

export class ConformanceChart extends React.Component<{ rows: ConformanceRow[] }> {
  render() {
    const { rows } = this.props;
    if (rows.length === 0) {
      return <p className="atlas-empty">No conformance data yet. Run <code>go run .</code> to populate.</p>;
    }
    const data = rows.map((r) => ({
      name: `${r.backend} (${r.device_id.slice(0, 14)})`,
      Pass: r.pass,
      Fail: r.fail,
      Unsupported: r.unsupported,
      Error: r.error,
    }));
    return (
      <div className="atlas-chart-box">
        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={data} margin={{ top: 12, right: 20, left: 0, bottom: 24 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
            <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
            <YAxis stroke="#94a3b8" fontSize={12} />
            <Tooltip contentStyle={{ background: '#0f172a', border: '1px solid #334155', color: '#f8fafc' }} />
            <Legend />
            <Bar dataKey="Pass" stackId="a" fill="#22c55e" radius={[4, 4, 0, 0]} />
            <Bar dataKey="Fail" stackId="a" fill="#ef4444" />
            <Bar dataKey="Unsupported" stackId="a" fill="#64748b" />
            <Bar dataKey="Error" stackId="a" fill="#f59e0b" />
          </BarChart>
        </ResponsiveContainer>
      </div>
    );
  }
}

export class ThroughputChart extends React.Component<{ points: ThroughputPoint[] }> {
  render() {
    const { points } = this.props;
    if (points.length === 0) {
      return <p className="atlas-empty">No benchmark data yet. Run <code>go run . --suite bench</code>.</p>;
    }
    return (
      <div className="atlas-chart-box">
        <ResponsiveContainer width="100%" height={340}>
          <BarChart data={points} margin={{ top: 12, right: 20, left: 0, bottom: 48 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
            <XAxis dataKey="label" stroke="#94a3b8" fontSize={11} angle={-20} textAnchor="end" interval={0} />
            <YAxis stroke="#94a3b8" fontSize={12} />
            <Tooltip contentStyle={{ background: '#0f172a', border: '1px solid #334155', color: '#f8fafc' }} />
            <Legend />
            <Bar dataKey="fwdSamplesPerSec" name="Forward (samples/s)" fill="#38bdf8" radius={[4, 4, 0, 0]} />
            <Bar dataKey="trainStepsPerSec" name="Train (steps/s)" fill="#a78bfa" radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    );
  }
}

export class LPDRadar extends React.Component<{ points: LPDRadarPoint[]; keys: string[] }> {
  render() {
    const { points, keys } = this.props;
    if (points.length === 0 || keys.length === 0) {
      return <p className="atlas-empty">No Lucy / LPD data yet. Run <code>go run . --suite lpd</code>.</p>;
    }
    return (
      <div className="atlas-chart-box">
        <ResponsiveContainer width="100%" height={340}>
          <RadarChart data={points}>
            <PolarGrid stroke="rgba(148,163,184,0.25)" />
            <PolarAngleAxis dataKey="metric" stroke="#cbd5e1" fontSize={12} />
            <PolarRadiusAxis angle={30} domain={[0, 100]} stroke="#64748b" fontSize={10} />
            {keys.map((k, idx) => (
              <Radar
                key={k}
                name={k}
                dataKey={k}
                stroke={PALETTE[idx % PALETTE.length]}
                fill={PALETTE[idx % PALETTE.length]}
                fillOpacity={0.2}
              />
            ))}
            <Legend />
            <Tooltip contentStyle={{ background: '#0f172a', border: '1px solid #334155', color: '#f8fafc' }} />
          </RadarChart>
        </ResponsiveContainer>
      </div>
    );
  }
}
