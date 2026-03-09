'use client';
import { useEffect, useState } from 'react';
import Card from '@/components/Card';

type HistoryRow = { step: number; timestamp?: string; parameters: Record<string, number | null>; predictions: { Pain_Level: number | null; Pain_Score: number | null } };
type RunMeta = { run_id: string; status: string; start_time: number | null; end_time: number | null; metrics: Record<string, number>; params: Record<string, string>; tags: Record<string, string> };

export default function Page({ params }: { params: { id: string } }) {
  const [meta, setMeta] = useState<RunMeta | null>(null);
  const [rows, setRows] = useState<HistoryRow[]>([]);
  const api = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

  useEffect(() => {
    const load = async () => {
      const res = await fetch(api + '/runs/' + params.id);
      const data = await res.json();
      setMeta(data.run);
      setRows(data.history || []);
    };
    load();
    const iv = setInterval(load, 10000);
    return () => clearInterval(iv);
  }, [params.id]);

  const keys = ["Heart_Rate_bpm","HRV","Respiratory_Rate","Systolic_BP","Diastolic_BP","Skin_Temperature","SpO2","EDA_GSR","Facial_Expression_Score","Vocal_Tone_Stress","Body_Movement","Muscle_Tension","Sleep_Quality","Medication_Intake","Patient_Reported_Score"];

  return (
    <div className="space-y-4">
      <Card title={`Run ${meta?.run_id?.slice(0, 8)}…`}>
        <div className="text-sm text-slate-400">
          Type: {meta?.tags?.run_type || 'train'} • Status: {meta?.status}
        </div>
      </Card>
      <Card title="Step-by-Step Parameters & Predictions">
        <div className="overflow-auto">
          <table className="table min-w-[1000px]">
            <thead>
              <tr>
                <th className="py-2 px-3">Step</th>
                <th className="py-2 px-3">Timestamp</th>
                {keys.map((k) => (
                  <th key={k} className="py-2 px-3">{k}</th>
                ))}
                <th className="py-2 px-3">Pain_Level</th>
                <th className="py-2 px-3">Pain_Score</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.step}>
                  <td className="py-1 px-3">{r.step}</td>
                  <td className="py-1 px-3">{r.timestamp || '-'}</td>
                  {keys.map((k) => (
                    <td key={k} className="py-1 px-3">
                      {r.parameters?.[k] != null ? Number(r.parameters[k]).toFixed(2) : '-'}
                    </td>
                  ))}
                  <td className="py-1 px-3">{r.predictions.Pain_Level ?? '-'}</td>
                  <td className="py-1 px-3">
                    {r.predictions.Pain_Score != null ? Number(r.predictions.Pain_Score).toFixed(2) : '-'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
