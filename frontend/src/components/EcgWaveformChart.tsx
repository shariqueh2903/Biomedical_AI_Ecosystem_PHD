import React from 'react';

interface Props {
  waveform: number[];
  saliency?: number[];
  title?: string;
  height?: number;
}

export const EcgWaveformChart: React.FC<Props> = ({ waveform, saliency, title, height = 220 }) => {
  if (!waveform.length) return null;
  const W = 760;
  const H = height;
  const padL = 48;
  const padR = 16;
  const padT = 18;
  const padB = 30;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const minV = Math.min(...waveform);
  const maxV = Math.max(...waveform);
  const span = Math.max(maxV - minV, 1e-4);

  const xOf = (i: number) => padL + (i / Math.max(waveform.length - 1, 1)) * plotW;
  const yOf = (v: number) => padT + (1 - (v - minV) / span) * plotH;

  const polyPoints = waveform.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(' ');
  const yTicks = [0, 0.25, 0.5, 0.75, 1];
  const xTicks = [0, 35, 70, 105, waveform.length - 1];

  return (
    <div className="w-full">
      {title && <div className="text-sm font-semibold text-slate-800 mb-2">{title}</div>}
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto bg-slate-50/90 rounded-xl border border-slate-200/90">
        {/* Horizontal grid */}
        {yTicks.map((t) => {
          const y = padT + (1 - t) * plotH;
          const v = minV + t * span;
          return (
            <g key={t}>
              <line x1={padL} x2={W - padR} y1={y} y2={y} stroke="#E2E8F0" strokeDasharray="3 3" />
              <text x={padL - 8} y={y + 4} textAnchor="end" fontSize="10" fill="#64748B">
                {v.toFixed(2)}
              </text>
            </g>
          );
        })}

        {/* Saliency bands */}
        {saliency && saliency.map((s, i) => {
          if (s < 0.3) return null;
          const bw = plotW / Math.max(waveform.length - 1, 1);
          return (
            <rect
              key={i}
              x={xOf(i) - bw / 2}
              y={padT}
              width={Math.max(bw, 1.5)}
              height={plotH}
              fill="#EF4444"
              opacity={Math.min(0.45, s * 0.45)}
            />
          );
        })}

        {/* Beat trace */}
        <polyline fill="none" stroke="#1D4ED8" strokeWidth="2.2" points={polyPoints} strokeLinejoin="round" />

        {/* X axis ticks */}
        {xTicks.map((idx) => (
          <text key={idx} x={xOf(idx)} y={H - 10} textAnchor="middle" fontSize="10" fill="#64748B">
            {idx}
          </text>
        ))}
        <text x={W / 2} y={H - 0} textAnchor="middle" fontSize="9.5" fill="#475569">
          Sample Index (140-point heartbeat window)
        </text>
      </svg>
      {saliency && (
        <div className="flex items-center gap-4 text-xs text-slate-600 mt-1.5">
          <span className="flex items-center gap-1.5">
            <span className="inline-block w-3 h-0.5 bg-blue-700" /> ECG Waveform
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block w-3 h-3 rounded-sm bg-red-400/50" /> High Gradient Attribution (Model Focus)
          </span>
        </div>
      )}
    </div>
  );
};
