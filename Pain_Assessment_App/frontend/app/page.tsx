'use client';
import { useEffect, useRef, useState } from 'react';

type Payload = {
  timestamp: string;
  parameters: Record<string, number>;
  predictions: { Pain_Level: number; Pain_Score: number };
  step: number;
};

const PARAM_SETS = [
  { title: 'Cardio', keys: ['Heart_Rate_bpm', 'HRV', 'Systolic_BP', 'Diastolic_BP', 'SpO2'] },
  { title: 'Physio', keys: ['Skin_Temperature', 'EDA_GSR', 'Respiratory_Rate'] },
  { title: 'Neuro-Muscular', keys: ['Muscle_Tension', 'Body_Movement', 'Sleep_Quality'] },
  { title: 'Affective', keys: ['Facial_Expression_Score', 'Vocal_Tone_Stress'] },
  { title: 'Logs', keys: ['Medication_Intake', 'Patient_Reported_Score'] },
];

const painColor = (level: number) => {
  switch (level) {
    case 0:
      return 'text-green-400';
    case 1:
      return 'text-yellow-400';
    case 2:
      return 'text-orange-400';
    case 3:
      return 'text-red-500';
    default:
      return 'text-slate-400';
  }
};

export default function Page() {
  const [payload, setPayload] = useState<Payload | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    const wsUrl = process.env.NEXT_PUBLIC_WS_URL || 'ws://localhost:8000/ws/live';
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;
    ws.onmessage = (ev) => {
      try {
        setPayload(JSON.parse(ev.data));
      } catch {}
    };
    ws.onopen = () => {
      const iv = setInterval(() => ws.send('ping'), 15000);
      return () => clearInterval(iv);
    };
    return () => ws.close();
  }, []);

  return (
    <div className="space-y-6">
      {/* Prediction + Status */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="card md:col-span-2">
          <h2 className="text-lg font-semibold mb-4">Current Prediction</h2>
          {payload ? (
            <div className="flex items-center gap-6">
              <div className={`text-6xl font-extrabold ${painColor(payload.predictions.Pain_Level)}`}>
                {payload.predictions.Pain_Level}
              </div>
              <div>
                <div className="text-sm text-slate-400">Pain Level (0–3)</div>
                <div className="text-3xl font-semibold mt-1">{payload.predictions.Pain_Score.toFixed(2)} / 10</div>
                <div className="text-xs text-slate-500 mt-1">Continuous Pain Score</div>
              </div>
            </div>
          ) : (
            <div className="text-slate-500">Waiting for first update…</div>
          )}
          <div className="text-xs text-slate-500 mt-4">Timestamp: {payload?.timestamp ?? '-'}</div>
        </div>

        <div className="card">
          <h2 className="text-lg font-semibold mb-4">System Status</h2>
          <ul className="text-sm space-y-2">
            <li className="flex items-center gap-2">
              <span className={`h-2 w-2 rounded-full ${payload ? 'bg-green-500' : 'bg-yellow-400 animate-pulse'}`}></span>
              <span>WebSocket: {payload ? 'Connected' : 'Connecting…'}</span>
            </li>
            <li>
              <span className="text-slate-400">Step:</span> {payload?.step ?? '-'}
            </li>
            <li>
              <span className="text-slate-400">Cadence:</span> every ~10s
            </li>
          </ul>
        </div>
      </div>

      {/* Parameter Groups */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
        {PARAM_SETS.map((group) => (
          <div key={group.title} className="card">
            <h3 className="font-semibold mb-4">{group.title}</h3>
            <div className="grid grid-cols-2 gap-3 text-sm">
              {group.keys.map((k) => (
                <div key={k} className="flex items-center rounded-lg px-3 py-2 bg-slate-800">
                  <span className="text-slate-400">{k}</span>
                  <span className="font-medium tabular-nums ml-3 shrink-0 text-right w-16">
                    {payload?.parameters?.[k] != null ? Number(payload.parameters[k]).toFixed(2) : '-'}
                  </span>
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
