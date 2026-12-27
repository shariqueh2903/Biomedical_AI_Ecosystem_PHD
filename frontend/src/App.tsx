import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  Brain,
  Cpu,
  Database,
  FileUp,
  HeartPulse,
  Info,
  Play,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Upload,
  X,
} from 'lucide-react';
import {
  fetchDemoSamples,
  fetchHealth,
  inspectFile,
  loadDemoSample,
  reloadModels,
  runCtsPredict,
  runEcgPredict,
  runEegPredict,
} from './api/client';
import type { AnalysisResult, DemoSample, HealthResponse, InspectResponse, Modality } from './types';
import { CtsForm } from './components/CtsForm';
import { EcgWaveformChart } from './components/EcgWaveformChart';
import { ResultDashboard } from './components/ResultDashboard';

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [demos, setDemos] = useState<DemoSample[]>([]);
  const [showAudit, setShowAudit] = useState(false);

  const [hint, setHint] = useState<'auto' | Modality>('auto');
  const [dragActive, setDragActive] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [inspectData, setInspectData] = useState<InspectResponse | null>(null);
  const [ctsValues, setCtsValues] = useState<Record<string, any>>({});
  const [ctsRowIdx, setCtsRowIdx] = useState(0);

  const [eegMap, setEegMap] = useState<Record<string, string>>({});
  const [eegStart, setEegStart] = useState(0);
  const [eegMax, setEegMax] = useState(12);
  const [eegCsvFs, setEegCsvFs] = useState(100);
  const [ecgSfreq, setEcgSfreq] = useState<string>('');
  const [threshold, setThreshold] = useState<number>(0.85);

  const [result, setResult] = useState<AnalysisResult | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadStartup = async () => {
    try {
      const [h, d] = await Promise.all([fetchHealth(), fetchDemoSamples()]);
      setHealth(h);
      setDemos(d.samples || []);
    } catch (e: any) {
      setError(`Unable to reach the local diagnostic server. Please verify the application service is running.${e?.message ? ` (${e.message})` : ''}`);
    }
  };

  useEffect(() => {
    loadStartup();
  }, []);

  const applyInspect = (data: InspectResponse) => {
    setInspectData(data);
    setResult(null);
    setError(null);
    if (data.modality === 'cts') {
      const rows = data.preview.rows || [];
      setCtsRowIdx(0);
      setCtsValues(rows[0] || {});
      setThreshold(0.7);
    } else if (data.modality === 'eeg') {
      setEegMap(data.preview.suggested_mapping || {});
      setEegStart(0);
      setEegMax(Math.min(12, Math.max(1, data.preview.estimated_epochs || 1)));
      setThreshold(0.85);
    } else {
      setThreshold(0.75);
    }
  };

  const handleFile = async (file: File) => {
    setBusy(true);
    setError(null);
    try {
      const res = await inspectFile(file, hint);
      applyInspect(res);
    } catch (e: any) {
      setError(e?.message || 'Could not parse uploaded file.');
    } finally {
      setBusy(false);
    }
  };

  const handleDemo = async (name: string) => {
    setBusy(true);
    setError(null);
    try {
      const res = await loadDemoSample(name);
      applyInspect(res);
    } catch (e: any) {
      setError(e?.message || 'Failed to load demo file.');
    } finally {
      setBusy(false);
    }
  };

  const openManualCts = () => {
    const cfg = health?.tracks.cts.config;
    if (!cfg) {
      setError('CTS model pipeline is not currently loaded. Please check the Diagnostic Model Registry.');
      return;
    }
    const defaults: Record<string, any> = {};
    for (const col of cfg.feature_columns || []) {
      const fm = cfg.feature_meta?.[col];
      defaults[col] = fm?.type === 'number' ? fm.median ?? 0 : fm?.mode ?? 0;
    }
    setCtsValues(defaults);
    setInspectData({
      file_token: 'manual',
      modality: 'cts',
      detect_reason: 'Manual clinical entry form',
      preview: {
        filename: 'Manual Entry',
        source_type: 'manual',
        rows: [defaults],
        auto_extracted_keys: [],
        feature_columns: cfg.feature_columns,
        feature_meta: cfg.feature_meta,
        warnings: [],
      },
    });
    setResult(null);
    setError(null);
    setThreshold(0.7);
  };

  const handleRunAnalysis = async (focusPos = 0) => {
    if (!inspectData) return;
    setBusy(true);
    setError(null);
    try {
      let out: AnalysisResult;
      if (inspectData.modality === 'ecg') {
        out = await runEcgPredict({
          file_token: inspectData.file_token,
          sfreq: ecgSfreq ? Number(ecgSfreq) : null,
          threshold,
        });
      } else if (inspectData.modality === 'cts') {
        out = await runCtsPredict({ values: ctsValues, threshold });
      } else {
        out = await runEegPredict({
          file_token: inspectData.file_token,
          channel_mapping: eegMap,
          start_epoch: eegStart,
          max_epochs: eegMax,
          focus_pos: focusPos,
          csv_sfreq: inspectData.preview.file_type === 'csv' ? eegCsvFs : null,
          threshold,
        });
      }
      setResult(out);
    } catch (e: any) {
      setError(e?.message || 'Inference failed.');
    } finally {
      setBusy(false);
    }
  };

  const resetAll = () => {
    setInspectData(null);
    setResult(null);
    setError(null);
  };

  const handleReload = async () => {
    setBusy(true);
    try {
      setHealth(await reloadModels());
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#F4F7FB]">
      {/* Header */}
      <header className="bg-gradient-to-r from-slate-950 via-slate-900 to-slate-950 text-white border-b border-slate-800/80 sticky top-0 z-30 shadow-sm">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3 cursor-pointer group" onClick={resetAll}>
            <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-blue-600 to-cyan-500 flex items-center justify-center shadow-md shadow-blue-900/40 ring-1 ring-white/15 transition-transform group-hover:scale-105">
              <Activity className="w-5 h-5 text-white" />
            </div>
            <div>
              <h1 className="text-base sm:text-lg font-bold tracking-tight leading-tight text-white">
                BioMedAI Clinical Suite
              </h1>
              <p className="text-[11px] text-slate-300 tracking-wide">
                Multi-Modal Diagnostics · ECG · EMG / CTS · Sleep EEG
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {health && (
              <div className="hidden sm:flex items-center gap-1.5 bg-white/5 border border-white/10 rounded-full px-1.5 py-1">
                {(['ecg', 'cts', 'eeg'] as Modality[]).map((t) => {
                  const ok = health.tracks[t].loaded;
                  return (
                    <span
                      key={t}
                      className={`inline-flex items-center gap-1.5 text-[11px] font-semibold px-2.5 py-0.5 rounded-full ${
                        ok ? 'bg-emerald-500/15 text-emerald-200' : 'bg-amber-500/15 text-amber-200'
                      }`}
                    >
                      <span
                        className={`w-1.5 h-1.5 rounded-full ${ok ? 'bg-emerald-400 shadow-[0_0_6px_rgba(52,211,153,0.85)]' : 'bg-amber-400'}`}
                      />
                      {t.toUpperCase()}
                    </span>
                  );
                })}
              </div>
            )}

            <button
              onClick={() => setShowAudit(true)}
              className="inline-flex items-center gap-1.5 text-xs font-medium bg-white/10 hover:bg-white/15 border border-white/15 text-slate-100 px-3 py-1.5 rounded-lg transition focus:outline-none focus:ring-2 focus:ring-sky-400/50"
            >
              <Database className="w-3.5 h-3.5 text-sky-300" /> Model Specs
            </button>
            <span className="inline-flex items-center gap-1.5 text-[11px] font-medium text-teal-200 bg-teal-500/15 border border-teal-400/30 px-2.5 py-1 rounded-full">
              <ShieldCheck className="w-3.5 h-3.5 text-teal-300" /> Private On-Premise
            </span>
          </div>
        </div>
      </header>

      {/* Body */}
      <main
        className={`flex-1 w-full ${
          !result && !inspectData ? 'hero-backdrop' : ''
        }`}
      >
        <div className="max-w-7xl w-full mx-auto px-4 sm:px-6 py-5 sm:py-6 space-y-5">
        {error && (
          <div className="bg-rose-50 border border-rose-200 text-rose-800 rounded-xl px-4 py-3 text-sm flex items-start justify-between gap-3">
            <span>{error}</span>
            <button onClick={() => setError(null)} className="text-rose-500 hover:text-rose-700">
              <X className="w-4 h-4" />
            </button>
          </div>
        )}

        {/* Step 3: Result Dashboard */}
        {result ? (
          <ResultDashboard
            result={result}
            onReset={resetAll}
            loadingEpoch={busy}
            onSelectEegEpoch={(pos) => handleRunAnalysis(pos)}
          />
        ) : inspectData ? (
          /* Step 2: Preview & Verify */
          <div className="card p-6 space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-slate-200">
              <div>
                <div className="flex items-center gap-2 flex-wrap">
                  <span className="px-2.5 py-0.5 rounded-full text-[11px] font-bold uppercase tracking-wide bg-gradient-to-r from-blue-600 to-sky-600 text-white shadow-sm">
                    Step 2 · Verify {inspectData.modality.toUpperCase()} Input
                  </span>
                  <span className="text-xs text-slate-600">{inspectData.detect_reason}</span>
                </div>
                <h2 className="text-xl font-bold text-slate-900 mt-1">{inspectData.preview.filename}</h2>
              </div>
              <button
                onClick={resetAll}
                className="text-xs font-medium text-slate-700 hover:text-slate-900 bg-white hover:bg-slate-50 border border-slate-200 px-3 py-1.5 rounded-lg transition focus:outline-none focus:ring-2 focus:ring-blue-100"
              >
                ← Choose Different File
              </button>
            </div>

            {inspectData.preview.warnings?.length > 0 && (
              <div className="space-y-1.5">
                {inspectData.preview.warnings.map((w: string, i: number) => (
                  <div key={i} className="text-xs bg-amber-50 border border-amber-200 text-amber-800 rounded-lg px-3 py-2">
                    {w}
                  </div>
                ))}
              </div>
            )}

            {/* ECG Verify */}
            {inspectData.modality === 'ecg' && (
              <div className="space-y-4">
                <EcgWaveformChart
                  waveform={inspectData.preview.preview_waveform}
                  title={`Preview Beat 0 (${inspectData.preview.beat_count} beat(s) detected, ${inspectData.preview.seq_len} samples/beat)`}
                />
                <div className="flex flex-wrap items-end gap-4">
                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1">
                      Optional Sampling Rate (Hz, for continuous CSV)
                    </label>
                    <input
                      type="number"
                      placeholder="Auto / 360"
                      value={ecgSfreq}
                      onChange={(e) => setEcgSfreq(e.target.value)}
                      className="input-clinical w-40"
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1">
                      Confidence Threshold ({(threshold * 100).toFixed(0)}%)
                    </label>
                    <input
                      type="range"
                      min="0.5"
                      max="0.95"
                      step="0.05"
                      value={threshold}
                      onChange={(e) => setThreshold(Number(e.target.value))}
                      className="w-44 accent-blue-600"
                    />
                  </div>
                </div>
              </div>
            )}

            {/* CTS Verify */}
            {inspectData.modality === 'cts' && (
              <div className="space-y-4">
                {inspectData.preview.rows?.length > 1 && (
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <span className="font-semibold text-slate-700">Select row from file:</span>
                    {inspectData.preview.rows.map((r: any, idx: number) => (
                      <button
                        key={idx}
                        onClick={() => {
                          setCtsRowIdx(idx);
                          setCtsValues(r);
                        }}
                        className={`px-3 py-1 rounded-lg border font-medium ${
                          ctsRowIdx === idx
                            ? 'bg-slate-900 text-white border-slate-900'
                            : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
                        }`}
                      >
                        Case {idx + 1}
                        {r._expected ? ` (${r._expected})` : ''}
                      </button>
                    ))}
                  </div>
                )}

                <CtsForm
                  columns={inspectData.preview.feature_columns}
                  values={ctsValues}
                  meta={inspectData.preview.feature_meta}
                  extractedKeys={inspectData.preview.auto_extracted_keys}
                  onChange={(col, val) => setCtsValues((prev) => ({ ...prev, [col]: val }))}
                />
              </div>
            )}

            {/* EEG Verify */}
            {inspectData.modality === 'eeg' && (
              <div className="space-y-5">
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-center">
                  {[
                    ['Format', String(inspectData.preview.file_type).toUpperCase()],
                    ['Sampling Rate', `${inspectData.preview.original_sfreq} Hz → 100 Hz`],
                    ['Duration', `${inspectData.preview.duration_sec} s`],
                    ['30s Epochs Found', inspectData.preview.estimated_epochs],
                  ].map(([k, v]) => (
                    <div key={String(k)} className="bg-slate-50 border border-slate-200 rounded-xl p-3">
                      <div className="text-[11px] text-slate-500">{k}</div>
                      <div className="text-sm font-bold text-slate-900 mt-0.5">{v}</div>
                    </div>
                  ))}
                </div>

                <div>
                  <div className="text-xs font-semibold text-slate-700 mb-2">
                    Channel Mapping (Required order: F4-C4, C4-P4, P4-O2)
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                    {['F4-C4', 'C4-P4', 'P4-O2'].map((reqCh) => (
                      <div key={reqCh}>
                        <label className="block text-[11px] text-slate-500 mb-1">Model slot: {reqCh}</label>
                        <select
                          value={eegMap[reqCh] || ''}
                          onChange={(e) => setEegMap((prev) => ({ ...prev, [reqCh]: e.target.value }))}
                          className="w-full border border-slate-300 rounded-xl px-3 py-2 text-sm bg-white outline-none focus:border-blue-600"
                        >
                          <option value="">-- Select channel --</option>
                          {(inspectData.preview.available_channels || []).map((c: string) => (
                            <option key={c} value={c}>
                              {c}
                            </option>
                          ))}
                        </select>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1">Start Epoch Index</label>
                    <input
                      type="number"
                      min={0}
                      max={Math.max(0, (inspectData.preview.estimated_epochs || 1) - 1)}
                      value={eegStart}
                      onChange={(e) => setEegStart(Number(e.target.value))}
                      className="input-clinical w-full"
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1">
                      Epochs to Analyze (up to 120 epochs per analysis)
                    </label>
                    <input
                      type="number"
                      min={1}
                      max={120}
                      value={eegMax}
                      onChange={(e) => setEegMax(Number(e.target.value))}
                      className="input-clinical w-full"
                    />
                  </div>
                  {inspectData.preview.file_type === 'csv' && (
                    <div>
                      <label className="block text-xs font-semibold text-slate-700 mb-1">CSV Sampling Rate (Hz)</label>
                      <input
                        type="number"
                        value={eegCsvFs}
                        onChange={(e) => setEegCsvFs(Number(e.target.value))}
                        className="input-clinical w-full"
                      />
                    </div>
                  )}
                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1">
                      Clinical Confidence Threshold ({(threshold * 100).toFixed(0)}%)
                    </label>
                    <input
                      type="range"
                      min="0.5"
                      max="0.95"
                      step="0.05"
                      value={threshold}
                      onChange={(e) => setThreshold(Number(e.target.value))}
                      className="w-full mt-2 accent-indigo-600"
                    />
                  </div>
                </div>
              </div>
            )}

            <div className="pt-4 border-t border-slate-200 flex justify-end">
              <button
                onClick={() => handleRunAnalysis(0)}
                disabled={busy}
                className="btn-primary-gradient inline-flex items-center gap-2 px-6 py-3 rounded-xl focus:outline-none focus:ring-2 focus:ring-blue-300"
              >
                <Play className="w-4 h-4 fill-current" />
                {busy ? 'Running Analysis...' : 'Run Analysis & Explainability'}
              </button>
            </div>
          </div>
        ) : (
          /* Step 1: Unified Input Hub */
          <div className="space-y-4">
            {/* Hero intro */}
            <div className="text-center max-w-3xl mx-auto space-y-2 pt-1 pb-1">
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-sky-800 bg-sky-50 border border-sky-200/90 px-3 py-1 rounded-full shadow-sm">
                <Sparkles className="w-3.5 h-3.5 text-sky-600" /> Explainable Multi-Modal Clinical Intelligence
              </span>
              <h2 className="text-2xl sm:text-[34px] font-extrabold text-slate-900 tracking-tight leading-tight">
                Precision Diagnostics for Biomedical Signals
              </h2>
              <p className="text-[13.5px] sm:text-sm text-slate-600 leading-relaxed max-w-2xl mx-auto">
                Upload cardiac waveforms (ECG), neuromuscular clinical reports (EMG/CTS), or overnight sleep recordings
                (EEG). The platform detects the signal modality, executes the validated model pipeline, and delivers
                explainable clinical insights locally.
              </p>
            </div>

            {/* Track Switcher (Segmented Pill Container) */}
            <div className="flex justify-center">
              <div className="inline-flex flex-wrap items-center justify-center gap-1 bg-slate-200/60 p-1 rounded-2xl border border-slate-200/80">
                {[
                  { id: 'auto', label: 'Auto-Detect', icon: Cpu },
                  { id: 'ecg', label: 'Heart (ECG)', icon: HeartPulse },
                  { id: 'cts', label: 'Nerve / CTS (EMG)', icon: Activity },
                  { id: 'eeg', label: 'Sleep (EEG)', icon: Brain },
                ].map((tab) => {
                  const Icon = tab.icon;
                  const active = hint === tab.id;
                  return (
                    <button
                      key={tab.id}
                      onClick={() => setHint(tab.id as any)}
                      className={`inline-flex items-center gap-2 px-3.5 py-2 rounded-xl text-xs font-semibold transition focus:outline-none focus:ring-2 focus:ring-blue-200 ${
                        active
                          ? 'bg-slate-900 text-white shadow-sm'
                          : 'text-slate-700 hover:text-slate-900 hover:bg-white/70'
                      }`}
                    >
                      <Icon className="w-3.5 h-3.5" /> {tab.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Drag & Drop Hub */}
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragActive(false);
                const f = e.dataTransfer.files?.[0];
                if (f) handleFile(f);
              }}
              onClick={() => fileInputRef.current?.click()}
              className={`rounded-2xl px-6 py-7 sm:py-8 text-center cursor-pointer border-2 border-dashed transition-all duration-200 bg-gradient-to-b from-white to-sky-50/35 shadow-[0_1px_3px_rgba(15,23,42,0.05),0_8px_24px_-12px_rgba(15,23,42,0.07)] ${
                dragActive
                  ? 'border-blue-600 bg-blue-50/70 scale-[1.005]'
                  : 'border-sky-200 hover:border-blue-500 hover:from-white hover:to-sky-50/70'
              }`}
            >
              <input
                ref={fileInputRef}
                type="file"
                className="hidden"
                accept=".edf,.bdf,.fif,.csv,.txt,.tsv,.xlsx,.xls,.npy,.dat,.hea,.pdf,.png,.jpg,.jpeg"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) handleFile(f);
                  e.target.value = '';
                }}
              />
              <div className="w-14 h-14 mx-auto rounded-2xl bg-gradient-to-br from-blue-50 to-cyan-50 text-blue-600 ring-1 ring-blue-100 shadow-sm flex items-center justify-center mb-3">
                {busy ? <RefreshCw className="w-7 h-7 animate-spin" /> : <Upload className="w-7 h-7" />}
              </div>
              <div className="text-base sm:text-lg font-bold text-slate-900">
                {busy ? 'Inspecting signal & format...' : 'Drag & drop a clinical file here, or click to browse'}
              </div>

              <div className="mt-3 flex flex-wrap items-center justify-center gap-2 text-[11px]">
                <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-indigo-50 text-indigo-800 border border-indigo-200/80 font-medium">
                  <span className="w-1.5 h-1.5 rounded-full bg-indigo-500" />
                  <strong className="font-semibold">EEG:</strong> .edf / .bdf / .fif
                </span>
                <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-rose-50 text-rose-800 border border-rose-200/80 font-medium">
                  <span className="w-1.5 h-1.5 rounded-full bg-rose-500" />
                  <strong className="font-semibold">ECG:</strong> .csv / .txt / .npy / .dat
                </span>
                <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-sky-50 text-sky-800 border border-sky-200/80 font-medium">
                  <span className="w-1.5 h-1.5 rounded-full bg-sky-600" />
                  <strong className="font-semibold">CTS:</strong> .csv / .xlsx / .pdf / .png
                </span>
              </div>

              <div className="mt-3 inline-flex items-center gap-1.5 text-xs font-medium text-slate-600">
                <FileUp className="w-3.5 h-3.5 text-teal-600" /> On-premise processing · Patient data never leaves this
                workstation
              </div>
            </div>

            {/* Equal-Height Color-Graded Track Cards */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 items-stretch">
              {/* Track 01 · ECG */}
              <div className="card-interactive border-t-4 border-t-rose-500 p-5 flex flex-col h-full justify-between gap-4 hover:bg-rose-50/20">
                <div className="flex items-start gap-3">
                  <div className="p-2.5 rounded-xl bg-rose-50 text-rose-600 ring-1 ring-rose-100 shrink-0">
                    <HeartPulse className="w-5 h-5" />
                  </div>
                  <div>
                    <div className="text-[10px] font-bold uppercase tracking-wider text-rose-600">Track 01</div>
                    <h3 className="text-sm font-bold text-slate-900">Heart Rhythm (ECG)</h3>
                    <p className="text-xs text-slate-600 mt-0.5">1D-CNN · 140-Point Beat · Gradient Saliency</p>
                  </div>
                </div>
                <div className="flex flex-wrap gap-2 pt-2 border-t border-slate-100">
                  {demos
                    .filter((d) => d.modality === 'ecg')
                    .map((d) => (
                      <button
                        key={d.name}
                        onClick={() => handleDemo(d.name)}
                        className="text-xs font-semibold bg-white hover:bg-rose-50 text-slate-700 hover:text-rose-700 border border-slate-200 hover:border-rose-200 px-3 py-1.5 rounded-lg transition focus:outline-none focus:ring-2 focus:ring-rose-200"
                      >
                        {d.name.includes('class_0')
                          ? 'Normal Sample'
                          : d.name.includes('class_1')
                          ? 'Abnormal Sample'
                          : d.name}
                      </button>
                    ))}
                </div>
              </div>

              {/* Track 02 · CTS */}
              <div className="card-interactive border-t-4 border-t-sky-600 p-5 flex flex-col h-full justify-between gap-4 hover:bg-sky-50/20">
                <div className="flex items-start gap-3">
                  <div className="p-2.5 rounded-xl bg-sky-50 text-sky-600 ring-1 ring-sky-100 shrink-0">
                    <Activity className="w-5 h-5" />
                  </div>
                  <div>
                    <div className="text-[10px] font-bold uppercase tracking-wider text-sky-600">Track 02</div>
                    <h3 className="text-sm font-bold text-slate-900">Nerve &amp; Muscle (CTS)</h3>
                    <p className="text-xs text-slate-600 mt-0.5">XGBoost + Random Forest · 11 Features · TreeSHAP</p>
                  </div>
                </div>
                <div className="flex flex-wrap gap-2 pt-2 border-t border-slate-100">
                  <button
                    onClick={openManualCts}
                    className="btn-primary-gradient text-xs px-3 py-1.5 rounded-lg focus:outline-none focus:ring-2 focus:ring-sky-200"
                  >
                    Clinical Entry Form
                  </button>
                  {demos
                    .filter((d) => d.modality === 'cts')
                    .map((d) => (
                      <button
                        key={d.name}
                        onClick={() => handleDemo(d.name)}
                        className="text-xs font-semibold bg-white hover:bg-sky-50 text-slate-700 hover:text-sky-700 border border-slate-200 hover:border-sky-200 px-3 py-1.5 rounded-lg transition focus:outline-none focus:ring-2 focus:ring-sky-200"
                      >
                        Sample Cases
                      </button>
                    ))}
                </div>
              </div>

              {/* Track 03 · EEG */}
              <div className="card-interactive border-t-4 border-t-indigo-500 p-5 flex flex-col h-full justify-between gap-4 hover:bg-indigo-50/20">
                <div className="flex items-start gap-3">
                  <div className="p-2.5 rounded-xl bg-indigo-50 text-indigo-600 ring-1 ring-indigo-100 shrink-0">
                    <Brain className="w-5 h-5" />
                  </div>
                  <div>
                    <div className="text-[10px] font-bold uppercase tracking-wider text-indigo-600">Track 03</div>
                    <h3 className="text-sm font-bold text-slate-900">Brain &amp; Sleep (EEG)</h3>
                    <p className="text-xs text-slate-600 mt-0.5">2D-CNN STFT · 4 Sleep Classes · IG Heatmap</p>
                  </div>
                </div>
                <div className="pt-2 border-t border-slate-100">
                  {demos.some((d) => d.modality === 'eeg') ? (
                    <div className="flex flex-wrap gap-2">
                      {demos
                        .filter((d) => d.modality === 'eeg')
                        .map((d) => (
                          <button
                            key={d.name}
                            onClick={() => handleDemo(d.name)}
                            className="text-xs font-semibold bg-white hover:bg-indigo-50 text-slate-700 hover:text-indigo-700 border border-slate-200 hover:border-indigo-200 px-3 py-1.5 rounded-lg transition focus:outline-none focus:ring-2 focus:ring-indigo-200"
                          >
                            {d.name}
                          </button>
                        ))}
                    </div>
                  ) : (
                    <p className="text-xs text-slate-600 leading-relaxed">
                      Upload any overnight PSG recording (.edf, .bdf, or .fif) above for automated 4-class sleep
                      analysis and spectrogram attribution.
                    </p>
                  )}
                </div>
              </div>
            </div>
          </div>
        )}
        </div>
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200/80 bg-white py-3 px-4 text-center text-xs text-slate-600">
        BioMedAI Clinical Suite · Clinical Decision-Support System · Developed by Avinash Khemraj Ikhar · Kalinga
        University, 2026 · On-Premise Privacy Architecture
      </footer>

      {/* Diagnostic Model Registry Modal */}
      {showAudit && (
        <div className="fixed inset-0 bg-slate-950/55 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div className="bg-white rounded-2xl max-w-2xl w-full p-6 shadow-2xl border border-slate-200/80 space-y-4 max-h-[85vh] overflow-y-auto">
            <div className="flex items-center justify-between border-b border-slate-200 pb-3">
              <h3 className="text-lg font-bold text-slate-900 flex items-center gap-2">
                <span className="p-1.5 rounded-lg bg-sky-50 text-sky-600 ring-1 ring-sky-100">
                  <Info className="w-4 h-4" />
                </span>
                Diagnostic Model Registry
              </h3>
              <button
                onClick={() => setShowAudit(false)}
                className="text-slate-500 hover:text-slate-900 p-1 rounded-lg hover:bg-slate-100 transition"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            {health ? (
              <div className="space-y-3">
                {(['ecg', 'cts', 'eeg'] as Modality[]).map((t) => {
                  const info = health.tracks[t];
                  const accent =
                    t === 'ecg'
                      ? 'border-l-rose-500'
                      : t === 'cts'
                      ? 'border-l-sky-600'
                      : 'border-l-indigo-500';
                  return (
                    <div
                      key={t}
                      className={`border border-slate-200/90 border-l-4 ${accent} rounded-xl p-4 space-y-1.5 text-xs bg-slate-50/40`}
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-bold text-sm uppercase text-slate-900">{t} Model Pipeline</span>
                        <span
                          className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full font-semibold ${
                            info.loaded
                              ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                              : 'bg-rose-50 text-rose-700 border border-rose-200'
                          }`}
                        >
                          <span
                            className={`w-1.5 h-1.5 rounded-full ${info.loaded ? 'bg-emerald-500' : 'bg-rose-500'}`}
                          />
                          {info.loaded ? `Loaded (${info.file_mb ?? '?'} MB)` : 'Missing'}
                        </span>
                      </div>
                      {info.error && <div className="text-rose-600 font-medium">{info.error}</div>}
                      {info.architecture && <div className="text-slate-700 font-medium">{info.architecture}</div>}
                      {info.config && (
                        <div className="text-slate-700 font-mono text-[11px] bg-white border border-slate-200/80 p-2.5 rounded-lg overflow-x-auto">
                          {JSON.stringify(
                            {
                              test_accuracy:
                                info.config.test_accuracy ?? info.config.xgb_test_accuracy ?? undefined,
                              rf_test_accuracy: info.config.rf_test_accuracy ?? undefined,
                              input_shape: info.config.input_shape ?? undefined,
                              classes: info.config.class_names ?? info.config.unique_labels ?? undefined,
                              stft_window: info.config.window ?? undefined,
                              actual_params: info.config.actual_params ?? info.config.params ?? undefined,
                              actual_padding: info.config.actual_padding ?? undefined,
                            },
                            null,
                            2
                          )}
                        </div>
                      )}
                    </div>
                  );
                })}
                <div className="flex justify-end pt-2">
                  <button
                    onClick={handleReload}
                    disabled={busy}
                    className="inline-flex items-center gap-1.5 bg-slate-900 text-white text-xs font-semibold px-4 py-2 rounded-lg hover:bg-slate-800 transition focus:outline-none focus:ring-2 focus:ring-slate-300"
                  >
                    <RefreshCw className={`w-3.5 h-3.5 ${busy ? 'animate-spin' : ''}`} /> Reload Models from Disk
                  </button>
                </div>
              </div>
            ) : (
              <p className="text-sm text-slate-600">Unable to fetch model status.</p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
