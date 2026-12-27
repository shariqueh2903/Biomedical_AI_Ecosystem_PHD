import React, { useState } from 'react';
import { AlertTriangle, CheckCircle2, Download, FileText, RefreshCw, ShieldAlert } from 'lucide-react';
import type { AnalysisResult, CtsResult, EcgResult, EegResult } from '../types';
import { downloadPdfReport } from '../api/client';
import { EcgWaveformChart } from './EcgWaveformChart';
import { ShapBarChart } from './ShapBarChart';
import { SpectrogramCanvas } from './SpectrogramCanvas';

interface Props {
  result: AnalysisResult;
  onReset: () => void;
  onSelectEegEpoch?: (pos: number) => void;
  loadingEpoch?: boolean;
}

const SLEEP_COLORS: Record<number, string> = {
  0: 'bg-emerald-500',
  1: 'bg-orange-500',
  2: 'bg-purple-600',
  3: 'bg-rose-600',
};

export const ResultDashboard: React.FC<Props> = ({ result, onReset, onSelectEegEpoch, loadingEpoch }) => {
  const [patientRef, setPatientRef] = useState('CASE-2026-001');
  const [downloading, setDownloading] = useState(false);

  const isHealthy =
    (result.modality === 'ecg' && result.predicted_class === 0) ||
    (result.modality === 'eeg' && result.predicted_class === 0) ||
    (result.modality === 'cts' && result.predicted_class === 0);

  const handlePdf = async () => {
    setDownloading(true);
    try {
      await downloadPdfReport(result, patientRef);
    } catch (err: any) {
      alert(err?.message || 'PDF download failed.');
    } finally {
      setDownloading(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Top Clinical Banner */}
      <div className={`card p-6 border-l-8 ${isHealthy ? 'border-l-emerald-500' : 'border-l-rose-500'}`}>
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div className="space-y-1.5">
            <div className="flex flex-wrap items-center gap-2">
              <span className="px-2.5 py-0.5 rounded-full text-[11px] font-bold uppercase tracking-wide bg-slate-900 text-white">
                {result.modality === 'ecg'
                  ? 'Track 01 · Heart Rhythm (ECG)'
                  : result.modality === 'cts'
                  ? 'Track 02 · Nerve & Muscle (CTS)'
                  : 'Track 03 · Brain & Sleep (EEG)'}
              </span>
              <span
                className={`px-2.5 py-0.5 rounded-full text-xs font-semibold ${
                  isHealthy
                    ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                    : 'bg-rose-50 text-rose-700 border border-rose-200'
                }`}
              >
                {result.severity}
              </span>
              <span className="px-2.5 py-0.5 rounded-full text-xs font-medium bg-blue-50 text-blue-700 border border-blue-200">
                {result.triage.urgency}
              </span>
            </div>

            <h2 className="text-2xl sm:text-3xl font-extrabold text-slate-900 tracking-tight flex items-center gap-2.5">
              {isHealthy ? (
                <CheckCircle2 className="w-7 h-7 text-emerald-600 shrink-0" />
              ) : (
                <AlertTriangle className="w-7 h-7 text-rose-600 shrink-0" />
              )}
              {result.prediction}
            </h2>

            <p className="text-xs text-slate-500">
              Model: <span className="font-medium text-slate-700">{result.model_meta.model_name}</span> · Latency:{' '}
              <span className="font-medium text-slate-700">{result.model_meta.processing_ms} ms</span>
              {result.model_meta.fp32_mb ? ` · FP32 Size: ${result.model_meta.fp32_mb} MB` : ''}
            </p>
          </div>

          <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-3">
            <div className="bg-slate-50 border border-slate-200 rounded-xl px-4 py-2.5 text-center min-w-[130px]">
              <div className="text-[11px] font-medium text-slate-500 uppercase">Confidence</div>
              <div className={`text-2xl font-extrabold ${result.low_confidence ? 'text-amber-600' : 'text-slate-900'}`}>
                {(result.confidence * 100).toFixed(1)}%
              </div>
              <div className="w-full h-1.5 bg-slate-200 rounded-full mt-1 overflow-hidden">
                <div
                  className={`h-full rounded-full ${result.low_confidence ? 'bg-amber-500' : isHealthy ? 'bg-emerald-500' : 'bg-blue-600'}`}
                  style={{ width: `${Math.min(100, result.confidence * 100)}%` }}
                />
              </div>
            </div>

            <div className="flex flex-col gap-2">
              <div className="flex items-center gap-1.5">
                <input
                  value={patientRef}
                  onChange={(e) => setPatientRef(e.target.value)}
                  placeholder="Patient Ref ID"
                  className="text-xs border border-slate-300 rounded-lg px-2.5 py-1.5 w-36 outline-none focus:border-blue-600 focus:ring-2 focus:ring-blue-100"
                />
                <button
                  onClick={handlePdf}
                  disabled={downloading}
                  className="btn-primary-gradient inline-flex items-center gap-1.5 text-xs px-3.5 py-2 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-200"
                >
                  <Download className="w-3.5 h-3.5" />
                  {downloading ? 'Building...' : 'PDF Report'}
                </button>
              </div>
              <button
                onClick={onReset}
                className="inline-flex items-center justify-center gap-1.5 text-xs font-medium text-slate-600 hover:text-slate-900 border border-slate-200 rounded-lg px-3 py-1.5 bg-white hover:bg-slate-50"
              >
                <RefreshCw className="w-3.5 h-3.5" /> Analyze Another Signal
              </button>
            </div>
          </div>
        </div>

        {result.low_confidence && (
          <div className="mt-4 flex items-center gap-2 text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded-xl px-3.5 py-2">
            <ShieldAlert className="w-4 h-4 shrink-0" />
            Low confidence alert: score is below the confidence threshold ({(result.threshold_used * 100).toFixed(0)}%).
            Recommend manual specialist confirmation.
          </div>
        )}

        {result.warnings && result.warnings.length > 0 && (
          <div className="mt-3 space-y-1">
            {result.warnings.map((w, i) => (
              <div key={i} className="text-xs text-amber-700 bg-amber-50/70 border border-amber-200 rounded-lg px-3 py-1.5">
                Note: {w}
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Main Grid */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        {/* Visual Evidence / XAI (2 cols) */}
        <div className="xl:col-span-2 card p-6 space-y-5">
          <h3 className="text-base font-bold text-slate-900">Visual Signal Evidence & Explainability (XAI)</h3>

          {result.modality === 'ecg' && <EcgDetails res={result as EcgResult} />}
          {result.modality === 'cts' && <CtsDetails res={result as CtsResult} />}
          {result.modality === 'eeg' && (
            <EegDetails res={result as EegResult} onSelectEpoch={onSelectEegEpoch} loadingEpoch={loadingEpoch} />
          )}
        </div>

        {/* Right Column: Probabilities + Triage */}
        <div className="space-y-6">
          <div className="card p-5 space-y-3">
            <h3 className="text-sm font-bold text-slate-900">Class Probability Breakdown</h3>
            <div className="space-y-2.5">
              {Object.entries(result.probabilities).map(([lbl, prob]) => (
                <div key={lbl} className="space-y-1">
                  <div className="flex justify-between text-xs font-medium text-slate-700">
                    <span>{lbl}</span>
                    <span className="font-bold text-slate-900">{(prob * 100).toFixed(2)}%</span>
                  </div>
                  <div className="h-2.5 w-full bg-slate-100 rounded-full overflow-hidden">
                    <div
                      className="h-full bg-blue-600 rounded-full transition-all"
                      style={{ width: `${Math.min(100, prob * 100)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>

            {result.modality === 'cts' && (result as CtsResult).rf_comparison && (
              <div className="mt-4 pt-3 border-t border-slate-200 space-y-1.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-slate-700">Random Forest Cross-Check</span>
                  <span
                    className={`px-2 py-0.5 rounded-full text-[10px] font-semibold ${
                      (result as CtsResult).models_agree
                        ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                        : 'bg-amber-50 text-amber-700 border border-amber-200'
                    }`}
                  >
                    {(result as CtsResult).models_agree ? 'Agrees with XGBoost' : 'Differs'}
                  </span>
                </div>
                <div className="text-xs text-slate-600">
                  Prediction: <strong className="text-slate-900">{(result as CtsResult).rf_comparison!.prediction}</strong> (
                  {((result as CtsResult).rf_comparison!.confidence * 100).toFixed(1)}%)
                </div>
              </div>
            )}
          </div>

          <div className="card p-5 space-y-3">
            <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
              <FileText className="w-4 h-4 text-blue-700" /> Clinical Triage Note
            </h3>
            <ul className="space-y-2 text-xs text-slate-700 leading-relaxed list-disc pl-4">
              {result.triage.recommendations.map((rec, i) => (
                <li key={i}>{rec}</li>
              ))}
            </ul>
            <div className="mt-3 p-3 rounded-xl bg-rose-50 border border-rose-200 text-xs text-rose-800 leading-relaxed">
              <strong>Clinical Notice:</strong> {result.triage.disclaimer}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

const EcgDetails: React.FC<{ res: EcgResult }> = ({ res }) => (
  <div className="space-y-5">
    <EcgWaveformChart
      waveform={res.waveform_normalized}
      saliency={res.saliency}
      title={`Beat #${res.focus_beat_index} — Normalized Input Waveform + Attribution Overlay`}
    />
    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-center">
      {[
        ['Beats Analyzed', res.beat_results.length],
        ['Normal / Abnormal', `${res.stats.normal_beats} / ${res.stats.abnormal_beats}`],
        ['Peak-to-Peak (norm)', res.stats.peak_to_peak],
        ['Peak Sample Index', res.stats.peak_position],
      ].map(([k, v]) => (
        <div key={String(k)} className="bg-slate-50 rounded-xl p-3 border border-slate-200">
          <div className="text-[11px] text-slate-500">{k}</div>
          <div className="text-sm font-bold text-slate-900 mt-0.5">{v}</div>
        </div>
      ))}
    </div>
    {res.beat_results.length > 1 && (
      <div className="overflow-x-auto max-h-48 border border-slate-200 rounded-xl">
        <table className="w-full text-xs">
          <thead className="bg-slate-50 text-slate-600 sticky top-0">
            <tr>
              <th className="text-left px-3 py-2">Beat #</th>
              <th className="text-left px-3 py-2">Prediction</th>
              <th className="text-right px-3 py-2">Confidence</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {res.beat_results.map((b) => (
              <tr key={b.index} className={b.predicted_class === 1 ? 'bg-rose-50/40' : ''}>
                <td className="px-3 py-1.5 font-medium">{b.index}</td>
                <td className="px-3 py-1.5">{b.label}</td>
                <td className="px-3 py-1.5 text-right font-semibold">{(b.confidence * 100).toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    )}
  </div>
);

const CtsDetails: React.FC<{ res: CtsResult }> = ({ res }) => (
  <div className="space-y-5">
    <ShapBarChart
      items={res.shap.contributions}
      targetClass={res.shap.target_class}
      baseVal={res.shap.base_value_log_odds}
      finalVal={res.shap.final_log_odds}
      method={res.shap.method}
    />
    <div className="pt-3 border-t border-slate-200">
      <div className="text-xs font-semibold text-slate-700 mb-2">Submitted Patient Values (11 Features)</div>
      <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-2 text-xs">
        {Object.entries(res.patient_values).map(([k, v]) => (
          <div key={k} className="bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1.5">
            <div className="text-[10px] text-slate-500 truncate">{k.replace(/_/g, ' ')}</div>
            <div className="font-bold text-slate-900">{v}</div>
          </div>
        ))}
      </div>
    </div>
  </div>
);

const EegDetails: React.FC<{
  res: EegResult;
  onSelectEpoch?: (pos: number) => void;
  loadingEpoch?: boolean;
}> = ({ res, onSelectEpoch, loadingEpoch }) => (
  <div className="space-y-5">
    <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
      <SpectrogramCanvas
        matrix={res.focus_epoch.spectrogram_db}
        mode="jet"
        title={`STFT Log-dB Spectrogram (Epoch #${res.focus_epoch.epoch_index})`}
        subtitle={`${res.focus_epoch.channels.join(', ')}`}
      />
      <SpectrogramCanvas
        matrix={res.focus_epoch.heatmap}
        mode="magma"
        title="Integrated Gradients Focus Map"
        subtitle={`${res.focus_epoch.label} · ${(res.focus_epoch.confidence * 100).toFixed(1)}%`}
      />
    </div>

    {/* Relative Band Power */}
    <div className="space-y-2">
      <div className="text-xs font-semibold text-slate-700">Relative EEG Band Power (Epoch #{res.focus_epoch.epoch_index})</div>
      <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
        {Object.entries(res.focus_epoch.band_power).map(([band, pct]) => (
          <div key={band} className="bg-slate-50 border border-slate-200 rounded-xl p-2.5 text-center">
            <div className="text-[10px] text-slate-500 leading-tight">{band}</div>
            <div className="text-base font-extrabold text-slate-900 mt-0.5">{pct}%</div>
          </div>
        ))}
      </div>
    </div>

    {/* Epoch Timeline */}
    {res.timeline.length > 1 && (
      <div className="space-y-2 pt-2 border-t border-slate-200">
        <div className="flex items-center justify-between text-xs">
          <span className="font-semibold text-slate-700">
            Epoch-by-Epoch Timeline ({res.timeline.length} of {res.total_epochs_in_file} clips in file — click any bar to inspect)
          </span>
          {loadingEpoch && <span className="text-blue-600 font-medium">Updating...</span>}
        </div>
        <div className="flex gap-1 overflow-x-auto pb-1">
          {res.timeline.map((item) => {
            const active = item.pos === res.focus_epoch.pos;
            return (
              <button
                key={item.pos}
                onClick={() => onSelectEpoch && onSelectEpoch(item.pos)}
                title={`Epoch #${item.epoch_index} (${item.time_start_sec}s): ${item.label} ${(item.confidence * 100).toFixed(1)}%`}
                className={`min-w-[18px] h-10 rounded-md transition ${SLEEP_COLORS[item.predicted_class] || 'bg-slate-400'} ${
                  active ? 'ring-2 ring-offset-2 ring-slate-900 scale-y-105' : 'opacity-80 hover:opacity-100'
                }`}
              />
            );
          })}
        </div>
        <div className="flex flex-wrap gap-3 text-[11px] text-slate-600">
          <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-sm bg-emerald-500" /> Normal</span>
          <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-sm bg-orange-500" /> Insomnia</span>
          <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-sm bg-purple-600" /> Narcolepsy</span>
          <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-sm bg-rose-600" /> Sleep Apnea</span>
        </div>
      </div>
    )}
  </div>
);
