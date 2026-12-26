import React from 'react';
import type { FeatureMeta } from '../types';

const LABELS: Record<string, { label: string; hint: string; options?: { val: number; text: string }[] }> = {
  Age: { label: 'Age (years)', hint: 'Training range: 18–80 yrs' },
  Sex: {
    label: 'Sex',
    hint: 'Binary encoded',
    options: [
      { val: 0, text: 'Female (0)' },
      { val: 1, text: 'Male (1)' },
    ],
  },
  Involved_Side: {
    label: 'Involved Hand Side',
    hint: 'Binary encoded',
    options: [
      { val: 0, text: 'Left (0)' },
      { val: 1, text: 'Right (1)' },
    ],
  },
  BMI: { label: 'BMI (kg/m²)', hint: 'Training range: 18.0–40.0' },
  Diabetes: {
    label: 'Diabetes History',
    hint: 'Binary encoded',
    options: [
      { val: 0, text: 'No (0)' },
      { val: 1, text: 'Yes (1)' },
    ],
  },
  Symptom_Duration: { label: 'Symptom Duration (months)', hint: 'Training range: 1–60 months' },
  NRS_Pain: { label: 'NRS Pain Score (0–10)', hint: 'Mild 0–2 · Mod 3–6 · Severe 7–10' },
  Nocturnal_Pain: {
    label: 'Nocturnal Pain',
    hint: 'Pain waking at night',
    options: [
      { val: 0, text: 'No (0)' },
      { val: 1, text: 'Yes (1)' },
    ],
  },
  Thenar_Weakness: {
    label: 'Thenar Muscle Weakness',
    hint: 'Thumb-base weakness',
    options: [
      { val: 0, text: 'Absent (0)' },
      { val: 1, text: 'Present (1)' },
    ],
  },
  CSA_Median_Nerve: { label: 'Median Nerve CSA (mm²)', hint: 'Ultrasound · Training range: 6.0–20.0 mm²' },
  PB_Flexor_Retinaculum: {
    label: 'Palmar Bowing (PB)',
    hint: 'IMPORTANT: Model expects 0.10–0.50 (verify units!)',
  },
};

interface Props {
  columns: string[];
  values: Record<string, any>;
  meta: Record<string, FeatureMeta>;
  extractedKeys?: string[];
  onChange: (col: string, val: number) => void;
}

export const CtsForm: React.FC<Props> = ({ columns, values, meta, extractedKeys = [], onChange }) => {
  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
      {columns.map((col) => {
        const info = LABELS[col] || { label: col.replace(/_/g, ' '), hint: '' };
        const fm = meta[col];
        const isExtracted = extractedKeys.includes(col);
        const val = values[col] ?? (fm?.type === 'number' ? fm.median ?? 0 : fm?.mode ?? 0);

        return (
          <div key={col} className="space-y-1">
            <div className="flex items-center justify-between gap-2">
              <label className="text-xs font-semibold text-slate-700">{info.label}</label>
              {isExtracted && (
                <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200">
                  Auto-read
                </span>
              )}
            </div>
            {info.options ? (
              <select
                value={Number(val)}
                onChange={(e) => onChange(col, Number(e.target.value))}
                className="w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm focus:border-blue-600 focus:ring-2 focus:ring-blue-100 outline-none"
              >
                {info.options.map((opt) => (
                  <option key={opt.val} value={opt.val}>
                    {opt.text}
                  </option>
                ))}
              </select>
            ) : (
              <input
                type="number"
                step={col === 'PB_Flexor_Retinaculum' || col === 'CSA_Median_Nerve' || col === 'BMI' ? '0.01' : '1'}
                value={val}
                onChange={(e) => onChange(col, Number(e.target.value))}
                className={`w-full rounded-xl border px-3 py-2 text-sm outline-none focus:ring-2 focus:ring-blue-100 ${
                  col === 'PB_Flexor_Retinaculum' && Number(val) > 1
                    ? 'border-amber-400 bg-amber-50'
                    : 'border-slate-300 focus:border-blue-600'
                }`}
              />
            )}
            <p className="text-[11px] text-slate-500">
              {info.hint}
              {!info.options && fm?.min !== undefined && fm?.max !== undefined && col !== 'PB_Flexor_Retinaculum'
                ? ` · [${fm.min}–${fm.max}]`
                : ''}
            </p>
          </div>
        );
      })}
    </div>
  );
};
