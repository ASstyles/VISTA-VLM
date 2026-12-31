import React, { useEffect, useState } from 'react';
import { Activity, AlertTriangle, CheckCircle2, Cpu, RefreshCw } from 'lucide-react';

const API_BASE_URL =
  (import.meta as unknown as { env?: Record<string, string> }).env?.VITE_API_BASE_URL ||
  'http://localhost:8000';

interface ResearchMetricsResponse {
  schema_version: string;
  available_artifacts: string[];
  artifacts: Record<string, Record<string, unknown>>;
}

export const LiveV82ResearchPanel: React.FC = () => {
  const [data, setData] = useState<ResearchMetricsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(true);

  const load = () => {
    setLoading(true);
    setError(null);
    fetch(`${API_BASE_URL}/research/metrics`)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((json: ResearchMetricsResponse) => setData(json))
      .catch((err) => setError(String(err)))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load();
  }, []);

  if (loading) {
    return (
      <div className="glass-panel p-5 rounded-2xl border border-slate-800 text-xs text-slate-400 flex items-center gap-2">
        <RefreshCw className="w-4 h-4 animate-spin text-cyan-400" />
        <span>Loading live V8.2 research artifacts from FastAPI...</span>
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="glass-panel p-5 rounded-2xl border border-amber-500/30 bg-amber-950/10 text-xs text-amber-200 flex items-center justify-between gap-4">
        <div className="flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
          <span>
            Live V8.2 research artifacts unavailable ({error || 'offline'}). Studio refuses to display fabricated metrics.
          </span>
        </div>
        <button
          onClick={load}
          className="px-3 py-1 rounded-lg bg-slate-900 border border-slate-700 hover:border-cyan-500 text-slate-200 cursor-pointer"
        >
          Retry
        </button>
      </div>
    );
  }

  const trackA = (data.artifacts.track_a_localization?.summary || {}) as Record<
    string,
    { macro?: Record<string, number>; defect_size?: Record<string, Record<string, number>> }
  >;
  const trackD = (data.artifacts.track_d_edge?.models || {}) as Record<
    string,
    { summary?: { macro?: Record<string, number> } }
  >;
  const perf = (data.artifacts.performance_cuda?.benchmarks || {}) as Record<
    string,
    { p50_ms?: number; p95_ms?: number; fps?: number; peak_vram_mb?: number }
  >;

  return (
    <div className="glass-panel p-5 rounded-2xl border border-cyan-500/25 space-y-4 shadow-xl">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="flex items-center gap-2 text-cyan-400 text-xs font-bold uppercase tracking-wider">
            <Activity className="w-4 h-4" />
            <span>Live V8.2 Backend Research Artifacts ({data.schema_version})</span>
          </div>
          <p className="text-xs text-slate-400 mt-0.5">
            Loaded directly from <code>/research/metrics</code> ({data.available_artifacts.length} verified JSON artifact(s)).
          </p>
        </div>
        <button
          onClick={load}
          className="px-2.5 py-1 text-xs rounded-lg bg-slate-900 border border-slate-700 hover:border-cyan-500 text-slate-300 flex items-center gap-1 cursor-pointer"
        >
          <RefreshCw className="w-3.5 h-3.5" /> Refresh
        </button>
      </div>

      {Object.keys(trackA).length > 0 && (
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-4">Model / Track (Canonical Set)</th>
                <th className="py-2 px-2 text-right">Img AUROC</th>
                <th className="py-2 px-2 text-right">Pix AUROC</th>
                <th className="py-2 px-2 text-right">AUPRO</th>
                <th className="py-2 px-2 text-right">IoU</th>
                <th className="py-2 px-2 text-right">Dice</th>
                <th className="py-2 pl-2 text-right">Tiny IoU</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-mono text-slate-200">
              {Object.entries(trackA).map(([name, val]) => (
                <tr key={name} className="hover:bg-slate-900/50">
                  <td className="py-2 pr-4 font-sans font-medium text-cyan-200">{name}</td>
                  <td className="py-2 px-2 text-right">{val.macro?.image_auroc?.toFixed(4) ?? '—'}</td>
                  <td className="py-2 px-2 text-right">{val.macro?.pixel_auroc?.toFixed(4) ?? '—'}</td>
                  <td className="py-2 px-2 text-right">{val.macro?.aupro?.toFixed(4) ?? '—'}</td>
                  <td className="py-2 px-2 text-right">{val.macro?.iou?.toFixed(4) ?? '—'}</td>
                  <td className="py-2 px-2 text-right">{val.macro?.dice?.toFixed(4) ?? '—'}</td>
                  <td className="py-2 pl-2 text-right">
                    {val.defect_size?.['tiny (<0.1%)']?.mean_iou?.toFixed(4) ?? '—'}
                  </td>
                </tr>
              ))}
              {Object.entries(trackD).map(([name, val]) => (
                <tr key={name} className="hover:bg-slate-900/50">
                  <td className="py-2 pr-4 font-sans font-medium text-emerald-300">VISTA-Edge: {name}</td>
                  <td className="py-2 px-2 text-right">{val.summary?.macro?.image_auroc?.toFixed(4) ?? '—'}</td>
                  <td className="py-2 px-2 text-right">{val.summary?.macro?.pixel_auroc?.toFixed(4) ?? '—'}</td>
                  <td className="py-2 px-2 text-right">{val.summary?.macro?.aupro?.toFixed(4) ?? '—'}</td>
                  <td className="py-2 px-2 text-right">{val.summary?.macro?.iou?.toFixed(4) ?? '—'}</td>
                  <td className="py-2 px-2 text-right">{val.summary?.macro?.dice?.toFixed(4) ?? '—'}</td>
                  <td className="py-2 pl-2 text-right">—</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {Object.keys(perf).length > 0 && (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2 pt-2 border-t border-slate-800/80">
          {Object.entries(perf).map(([name, m]) => (
            <div key={name} className="rounded-xl bg-slate-900/70 border border-slate-800 p-3">
              <div className="flex items-center justify-between text-[11px] text-slate-400 mb-1">
                <span className="truncate font-mono">{name}</span>
                <Cpu className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
              </div>
              <div className="text-sm font-bold text-white font-mono">
                P50 {m.p50_ms?.toFixed(1)} ms · P95 {m.p95_ms?.toFixed(1)} ms
              </div>
              <div className="text-[11px] text-emerald-400 font-mono flex items-center gap-1 mt-0.5">
                <CheckCircle2 className="w-3 h-3" /> {m.fps?.toFixed(1)} FPS
                {m.peak_vram_mb != null ? ` · ${m.peak_vram_mb.toFixed(0)} MB VRAM` : ''}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
