'use client';
import { useEffect, useState } from 'react';
import Card from '@/components/Card';
import Badge from '@/components/Badge';

type RunRow = {
  run_id: string;
  status: string;
  start_time: number | null;
  end_time: number | null;
  metrics: Record<string, number>;
  params: Record<string, string>;
  tags: Record<string, string>;
};

export default function Runs() {
  const [rows, setRows] = useState<RunRow[]>([]);
  const api = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

  useEffect(() => {
    const load = async () => {
      const res = await fetch(api + '/runs');
      const data = await res.json();
      setRows(data.runs || []);
    };
    load();
    const iv = setInterval(load, 8000);
    return () => clearInterval(iv);
  }, []);

  const fmt = (ms: number | null) => (ms ? new Date(ms).toLocaleString() : '-');

  return (
    <Card title="Previous Runs">
      <div className="text-sm text-slate-400 mb-3">Auto-refresh ~8s</div>
      <div className="overflow-auto rounded-lg border border-slate-800">
        <table className="table">
          <thead>
            <tr>
              <th className="py-2 px-3">Run ID</th>
              <th className="py-2 px-3">Type</th>
              <th className="py-2 px-3">Status</th>
              <th className="py-2 px-3">Start</th>
              <th className="py-2 px-3">End</th>
              <th className="py-2 px-3">Highlights</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.run_id}>
                <td className="py-2 px-3 font-mono text-brand-500">
                  <a href={`/runs/${r.run_id}`} className="hover:underline">
                    {r.run_id.slice(0, 8)}…
                  </a>
                </td>
                <td className="py-2 px-3">{r.tags?.run_type || 'train'}</td>
                <td className="py-2 px-3"><Badge status={r.status} /></td>
                <td className="py-2 px-3">{fmt(r.start_time)}</td>
                <td className="py-2 px-3">{fmt(r.end_time)}</td>
                <td className="py-2 px-3 space-x-2">
                  {'cls_accuracy' in r.metrics && (
                    <span className="badge bg-blue-500/20 text-blue-400">
                      acc={r.metrics['cls_accuracy'].toFixed(3)}
                    </span>
                  )}
                  {'reg_rmse' in r.metrics && (
                    <span className="badge bg-purple-500/20 text-purple-400">
                      rmse={r.metrics['reg_rmse'].toFixed(3)}
                    </span>
                  )}
                  {'tick' in r.metrics && <span className="badge badge-running">live…</span>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}
