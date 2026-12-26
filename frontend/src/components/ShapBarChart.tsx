import React from 'react';
import type { ShapItem } from '../types';

interface Props {
  items: ShapItem[];
  targetClass: string;
  baseVal: number;
  finalVal: number;
  method: string;
}

export const ShapBarChart: React.FC<Props> = ({ items, targetClass, baseVal, finalVal, method }) => {
  const top = items.slice(0, 10);
  const maxAbs = Math.max(...top.map((i) => Math.abs(i.contribution)), 0.01);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
        <span>
          Target class: <strong className="text-slate-900">{targetClass}</strong> · Base log-odds:{' '}
          <strong className="text-slate-900">{baseVal.toFixed(3)}</strong> → Final:{' '}
          <strong className="text-slate-900">{finalVal.toFixed(3)}</strong>
        </span>
        <span className="px-2 py-0.5 rounded-full bg-slate-100 border border-slate-200 font-medium">
          {method === 'xgboost_native_treeshap' ? 'Exact TreeSHAP (XGBoost)' : method}
        </span>
      </div>

      <div className="space-y-2">
        {top.map((it) => {
          const pct = Math.min(100, (Math.abs(it.contribution) / maxAbs) * 100);
          const pos = it.contribution >= 0;
          return (
            <div key={it.feature} className="grid grid-cols-12 items-center gap-2 text-xs">
              <div className="col-span-4 truncate font-medium text-slate-700" title={it.feature}>
                {it.feature.replace(/_/g, ' ')}{' '}
                <span className="text-slate-400 font-normal">({it.raw_value.toFixed(2)})</span>
              </div>
              <div className="col-span-6 flex items-center bg-slate-100 rounded-md h-5 relative overflow-hidden">
                <div className="absolute left-1/2 top-0 bottom-0 w-px bg-slate-300 z-10" />
                {pos ? (
                  <div
                    className="h-full bg-rose-500 rounded-r-md"
                    style={{ marginLeft: '50%', width: `${pct * 0.5}%` }}
                  />
                ) : (
                  <div
                    className="h-full bg-teal-600 rounded-l-md"
                    style={{ marginLeft: `${50 - pct * 0.5}%`, width: `${pct * 0.5}%` }}
                  />
                )}
              </div>
              <div className={`col-span-2 text-right font-semibold ${pos ? 'text-rose-600' : 'text-teal-700'}`}>
                {pos ? '+' : ''}
                {it.contribution.toFixed(3)}
              </div>
            </div>
          );
        })}
      </div>

      <div className="flex items-center gap-4 text-[11px] text-slate-500 pt-1">
        <span className="flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-sm bg-rose-500" /> Pushes toward {targetClass}
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-sm bg-teal-600" /> Pushes away from {targetClass}
        </span>
      </div>
    </div>
  );
};
