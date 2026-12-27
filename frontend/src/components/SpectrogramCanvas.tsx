import React, { useEffect, useRef } from 'react';

interface Props {
  matrix: number[][];
  mode: 'jet' | 'magma';
  title: string;
  subtitle?: string;
}

function jetColor(t: number): [number, number, number] {
  const v = Math.max(0, Math.min(1, t));
  const r = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 3)));
  const g = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 2)));
  const b = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 1)));
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

function magmaColor(t: number): [number, number, number] {
  const v = Math.max(0, Math.min(1, t));
  // Smooth high-contrast heat palette (dark navy -> violet -> orange -> pale yellow)
  const stops: [number, number, number][] = [
    [15, 23, 42],
    [109, 40, 217],
    [225, 29, 72],
    [249, 115, 22],
    [254, 240, 138],
  ];
  const scaled = v * (stops.length - 1);
  const lo = Math.floor(scaled);
  const hi = Math.min(stops.length - 1, lo + 1);
  const f = scaled - lo;
  return [
    Math.round(stops[lo][0] + f * (stops[hi][0] - stops[lo][0])),
    Math.round(stops[lo][1] + f * (stops[hi][1] - stops[lo][1])),
    Math.round(stops[lo][2] + f * (stops[hi][2] - stops[lo][2])),
  ];
}

export const SpectrogramCanvas: React.FC<Props> = ({ matrix, mode, title, subtitle }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !matrix.length || !matrix[0].length) return;
    const rows = matrix.length;
    const cols = matrix[0].length;
    canvas.width = cols;
    canvas.height = rows;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let minV = Infinity;
    let maxV = -Infinity;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const val = matrix[r][c];
        if (val < minV) minV = val;
        if (val > maxV) maxV = val;
      }
    }
    const span = Math.max(maxV - minV, 1e-6);
    const img = ctx.createImageData(cols, rows);
    for (let r = 0; r < rows; r++) {
      const y = rows - 1 - r; // flip so 0 Hz is at the bottom
      for (let c = 0; c < cols; c++) {
        const t = (matrix[r][c] - minV) / span;
        const [rr, gg, bb] = mode === 'jet' ? jetColor(t) : magmaColor(t);
        const idx = (y * cols + c) * 4;
        img.data[idx] = rr;
        img.data[idx + 1] = gg;
        img.data[idx + 2] = bb;
        img.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [matrix, mode]);

  return (
    <div className="space-y-1.5">
      <div className="flex items-baseline justify-between">
        <span className="text-xs font-semibold text-slate-800">{title}</span>
        {subtitle && <span className="text-xs text-slate-600">{subtitle}</span>}
      </div>
      <div className="relative rounded-xl overflow-hidden border border-slate-200/90 bg-slate-900 shadow-sm">
        <canvas ref={canvasRef} className="w-full h-44 block" style={{ imageRendering: 'auto' }} />
        <div className="absolute left-1.5 top-1 text-[10px] font-semibold text-white/90 drop-shadow">50 Hz</div>
        <div className="absolute left-1.5 bottom-1 text-[10px] font-semibold text-white/90 drop-shadow">0 Hz</div>
        <div className="absolute right-1.5 bottom-1 text-[10px] font-semibold text-white/90 drop-shadow">30 s</div>
      </div>
    </div>
  );
};
