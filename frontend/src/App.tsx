import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  Brain,
  CheckCircle2,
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
  XCircle,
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
      setError(`Backend offline or unreachable: ${e?.message}. Make sure Start_Biomedical_AI.bat is running.`);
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
      setError('CTS model is not loaded yet. Copy exported_cts/ into backend/models_store/.');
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
    <div className="min-h-screen flex flex-col">
      {/* Header */}
      <header className="bg-slate-900 text-white border-b border-slate-800 sticky top-0 z-30">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3.5 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3 cursor-pointer" onClick={resetAll}>
            <div className="w-10 h-10 rounded-xl bg-blue-600 flex items-center justify-center shadow-inner">
              <Activity className="w-5 h-5 text-white" />
            </div>
            <div>
              <h1 className="text-base sm:text-lg font-bold tracking-tight leading-tight">
                Biomedical AI Offline Ecosystem
              </h1>
              <p className="text-[11px] text-slate-300">
                Multi-Modal Diagnostics · Heart (ECG) · Nerve (EMG/CTS) · Brain & Sleep (EEG)
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {health &&
              (['ecg', 'cts', 'eeg'] as Modality[]).map((t) => {
                const ok = health.tracks[t].loaded;
                return (
                  <span
                    key={t}
                    className={`inline-flex items-center gap-1.5 text-[11px] font-semibold px-2.5 py-1 rounded-full border ${
                      ok
                        ? 'bg-emerald-500/15 border-emerald-400/40 text-emerald-200'
                        : 'bg-amber-500/15 border-amber-400/40 text-amber-200'
                    }`}
                  >
                    {ok ? <CheckCircle2 className="w-3 h-3" /> : <XCircle className="w-3 h-3" />}
                    {t.toUpperCase()}
                  </span>
                );
              })}

            <button
              onClick={() => setShowAudit(true)}
              className="inline-flex items-center gap-1 text-xs font-medium bg-slate-800 hover:bg-slate-700 border border-slate-700 px-3 py-1.5 rounded-lg"
            >
              <Database className="w-3.5 h-3.5" /> Model Specs
            </button>
            <span className="inline-flex items-center gap-1 text-[11px] font-medium text-sky-200 bg-sky-500/15 border border-sky-400/30 px-2.5 py-1 rounded-full">
              <ShieldCheck className="w-3.5 h-3.5" /> Offline Local PC
            </span>
          </div>
        </div>
      </header>

      {/* Body */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-7 space-y-6">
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
                <div className="flex items-center gap-2">
                  <span className="px-2.5 py-0.5 rounded-full text-[11px] font-bold uppercase bg-blue-600 text-white">
                    Step 2 · Verify {inspectData.modality.toUpperCase()} Input
                  </span>
                  <span className="text-xs text-slate-500">{inspectData.detect_reason}</span>
                </div>
                <h2 className="text-xl font-bold text-slate-900 mt-1">{inspectData.preview.filename}</h2>
              </div>
              <button
                onClick={resetAll}
                className="text-xs font-medium text-slate-600 hover:text-slate-900 border border-slate-200 px-3 py-1.5 rounded-lg"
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
                      className="border border-slate-300 rounded-lg px-3 py-2 text-sm w-40 outline-none focus:border-blue-600"
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1">
                      Safety Confidence Threshold ({(threshold * 100).toFixed(0)}%)
                    </label>
                    <input
                      type="range"
                      min="0.5"
                      max="0.95"
                      step="0.05"
                      value={threshold}
                      onChange={(e) => setThreshold(Number(e.target.value))}
                      className="w-44"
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
                      className="w-full border border-slate-300 rounded-xl px-3 py-2 text-sm"
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1">
                      Epochs to Analyze (max 120 for fast live demo)
                    </label>
                    <input
                      type="number"
                      min={1}
                      max={120}
                      value={eegMax}
                      onChange={(e) => setEegMax(Number(e.target.value))}
                      className="w-full border border-slate-300 rounded-xl px-3 py-2 text-sm"
                    />
                  </div>
                  {inspectData.preview.file_type === 'csv' && (
                    <div>
                      <label className="block text-xs font-semibold text-slate-700 mb-1">CSV Sampling Rate (Hz)</label>
                      <input
                        type="number"
                        value={eegCsvFs}
                        onChange={(e) => setEegCsvFs(Number(e.target.value))}
                        className="w-full border border-slate-300 rounded-xl px-3 py-2 text-sm"
                      />
                    </div>
                  )}
                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1">
                      AASM Demo Confidence Threshold ({(threshold * 100).toFixed(0)}%)
                    </label>
                    <input
                      type="range"
                      min="0.5"
                      max="0.95"
                      step="0.05"
                      value={threshold}
                      onChange={(e) => setThreshold(Number(e.target.value))}
                      className="w-full mt-2"
                    />
                  </div>
                </div>
              </div>
            )}

            <div className="pt-4 border-t border-slate-200 flex justify-end">
              <button
                onClick={() => handleRunAnalysis(0)}
                disabled={busy}
                className="inline-flex items-center gap-2 bg-blue-600 hover:bg-blue-700 text-white font-semibold px-6 py-3 rounded-xl shadow-sm transition disabled:opacity-50"
              >
                <Play className="w-4 h-4 fill-current" />
                {busy ? 'Running Offline AI...' : 'Run AI Analysis & XAI'}
              </button>
            </div>
          </div>
        ) : (
          /* Step 1: Unified Input Hub */
          <div className="space-y-6">
            {/* Hero intro */}
            <div className="text-center max-w-3xl mx-auto space-y-2 py-2">
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-blue-700 bg-blue-50 border border-blue-200 px-3 py-1 rounded-full">
                <Sparkles className="w-3.5 h-3.5" /> Ph.D. Live Defense Demonstration · Kalinga University, 2026
              </span>
              <h2 className="text-2xl sm:text-4xl font-extrabold text-slate-900 tracking-tight">
                Upload Any Clinical Signal or Lab Report
              </h2>
              <p className="text-sm text-slate-600">
                Drop ECG waveforms, EMG/CTS clinical tables or PDFs, or Sleep EEG recordings (.edf). The offline router
                validates format, runs the dedicated AI brain, and generates explainable clinical triage locally.
              </p>
            </div>

            {/* Track Switcher */}
            <div className="flex flex-wrap items-center justify-center gap-2">
              {[
                { id: 'auto', label: 'Auto-Detect Format', icon: Cpu },
                { id: 'ecg', label: 'Heart (ECG)', icon: HeartPulse },
                { id: 'cts', label: 'Nerve / CTS (EMG)', icon: Activity },
                { id: 'eeg', label: 'Sleep (EEG / EDF)', icon: Brain },
              ].map((tab) => {
                const Icon = tab.icon;
                const active = hint === tab.id;
                return (
                  <button
                    key={tab.id}
                    onClick={() => setHint(tab.id as any)}
                    className={`inline-flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-semibold border transition ${
                      active
                        ? 'bg-slate-900 text-white border-slate-900 shadow-sm'
                        : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
                    }`}
                  >
                    <Icon className="w-3.5 h-3.5" /> {tab.label}
                  </button>
                );
              })}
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
              className={`card p-10 text-center cursor-pointer border-2 border-dashed transition ${
                dragActive ? 'border-blue-600 bg-blue-50/70' : 'border-slate-300 hover:border-blue-400 hover:bg-slate-50/70'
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
              <div className="w-14 h-14 mx-auto rounded-2xl bg-blue-50 text-blue-600 flex items-center justify-center mb-3">
                {busy ? <RefreshCw className="w-7 h-7 animate-spin" /> : <Upload className="w-7 h-7" />}
              </div>
              <div className="text-lg font-bold text-slate-900">
                {busy ? 'Inspecting signal & format...' : 'Drag & drop file here, or click to browse'}
              </div>
              <p className="text-xs text-slate-500 mt-1.5">
                Supported: <strong>.edf / .bdf / .fif</strong> (Sleep EEG) · <strong>.csv / .txt / .npy / .dat</strong> (ECG) ·{' '}
                <strong>.csv / .xlsx / .pdf / .png</strong> (CTS Lab Reports)
              </p>
              <div className="mt-4 inline-flex items-center gap-2 text-xs text-slate-500">
                <FileUp className="w-3.5 h-3.5" /> Zero cloud uploads — processed 100% locally in RAM
              </div>
            </div>

            {/* Quick Action Cards */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div className="card p-5 space-y-3">
                <div className="flex items-center gap-2.5">
                  <div className="p-2 rounded-lg bg-rose-50 text-rose-600">
                    <HeartPulse className="w-5 h-5" />
                  </div>
                  <div>
                    <h3 className="text-sm font-bold text-slate-900">Track 01 · Heart (ECG)</h3>
                    <p className="text-[11px] text-slate-500">1D-CNN · 140-pt beat · Normal vs. Abnormal</p>
                  </div>
                </div>
                <div className="flex flex-wrap gap-2">
                  {demos
                    .filter((d) => d.modality === 'ecg')
                    .map((d) => (
                      <button
                        key={d.name}
                        onClick={() => handleDemo(d.name)}
                        className="text-xs font-medium bg-slate-50 hover:bg-rose-50 hover:text-rose-700 border border-slate-200 px-2.5 py-1.5 rounded-lg"
                      >
                        Try {d.name.includes('class_0') ? 'Normal Beat' : d.name.includes('class_1') ? 'Abnormal Beat' : d.name}
                      </button>
                    ))}
                </div>
              </div>

              <div className="card p-5 space-y-3">
                <div className="flex items-center gap-2.5">
                  <div className="p-2 rounded-lg bg-blue-50 text-blue-600">
                    <Activity className="w-5 h-5" />
                  </div>
                  <div>
                    <h3 className="text-sm font-bold text-slate-900">Track 02 · Nerve (CTS)</h3>
                    <p className="text-[11px] text-slate-500">XGBoost + RF + TreeSHAP · 11 features</p>
                  </div>
                </div>
                <div className="flex flex-wrap gap-2">
                  <button
                    onClick={openManualCts}
                    className="text-xs font-semibold bg-blue-600 hover:bg-blue-700 text-white px-3 py-1.5 rounded-lg"
                  >
                    + Manual Entry Form
                  </button>
                  {demos
                    .filter((d) => d.modality === 'cts')
                    .map((d) => (
                      <button
                        key={d.name}
                        onClick={() => handleDemo(d.name)}
                        className="text-xs font-medium bg-slate-50 hover:bg-blue-50 hover:text-blue-700 border border-slate-200 px-2.5 py-1.5 rounded-lg"
                      >
                        Load Demo Cases
                      </button>
                    ))}
                </div>
              </div>

              <div className="card p-5 space-y-3">
                <div className="flex items-center gap-2.5">
                  <div className="p-2 rounded-lg bg-purple-50 text-purple-600">
                    <Brain className="w-5 h-5" />
                  </div>
                  <div>
                    <h3 className="text-sm font-bold text-slate-900">Track 03 · Sleep (EEG)</h3>
                    <p className="text-[11px] text-slate-500">2D-CNN STFT · 4 Sleep Classes · IG Heatmap</p>
                  </div>
                </div>
                {demos.some((d) => d.modality === 'eeg') ? (
                  <div className="flex flex-wrap gap-2">
                    {demos
                      .filter((d) => d.modality === 'eeg')
                      .map((d) => (
                        <button
                          key={d.name}
                          onClick={() => handleDemo(d.name)}
                          className="text-xs font-medium bg-slate-50 hover:bg-purple-50 hover:text-purple-700 border border-slate-200 px-2.5 py-1.5 rounded-lg"
                        >
                          Try {d.name}
                        </button>
                      ))}
                  </div>
                ) : (
                  <p className="text-[11px] text-slate-500 leading-relaxed">
                    Drop any CAP Sleep <strong>.edf</strong> file (e.g., <code>n1.edf</code>, <code>ins1.edf</code>,{' '}
                    <code>sdb1.edf</code>) above — or copy a trimmed clip into <code>demo_samples/</code>.
                  </p>
                )}
              </div>
            </div>
          </div>
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200 bg-white py-3.5 px-4 text-center text-[11px] text-slate-500">
        Research Decision-Support Prototype · Avinash Khemraj Ikhar (Ph.D. Defense, Kalinga University, 2026) · Offline
        Local Execution (HIPAA/GDPR-Style Data Minimization)
      </footer>

      {/* Model Audit Modal */}
      {showAudit && (
        <div className="fixed inset-0 bg-slate-900/50 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div className="bg-white rounded-2xl max-w-2xl w-full p-6 shadow-xl space-y-4 max-h-[85vh] overflow-y-auto">
            <div className="flex items-center justify-between border-b border-slate-200 pb-3">
              <h3 className="text-lg font-bold text-slate-900 flex items-center gap-2">
                <Info className="w-5 h-5 text-blue-600" /> Loaded Model Registry & Verification
              </h3>
              <button onClick={() => setShowAudit(false)} className="text-slate-400 hover:text-slate-700">
                <X className="w-5 h-5" />
              </button>
            </div>
            {health ? (
              <div className="space-y-3">
                {(['ecg', 'cts', 'eeg'] as Modality[]).map((t) => {
                  const info = health.tracks[t];
                  return (
                    <div key={t} className="border border-slate-200 rounded-xl p-4 space-y-1.5 text-xs">
                      <div className="flex items-center justify-between">
                        <span className="font-bold text-sm uppercase text-slate-900">{t} Model Brain</span>
                        <span
                          className={`px-2 py-0.5 rounded-full font-semibold ${
                            info.loaded ? 'bg-emerald-50 text-emerald-700' : 'bg-rose-50 text-rose-700'
                          }`}
                        >
                          {info.loaded ? `Loaded (${info.file_mb ?? '?'} MB)` : 'Missing'}
                        </span>
                      </div>
                      {info.error && <div className="text-rose-600 font-medium">{info.error}</div>}
                      {info.architecture && <div className="text-slate-700">{info.architecture}</div>}
                      {info.config && (
                        <div className="text-slate-500 font-mono text-[10px] bg-slate-50 p-2 rounded-lg overflow-x-auto">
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
                    className="inline-flex items-center gap-1.5 bg-slate-900 text-white text-xs font-semibold px-4 py-2 rounded-lg hover:bg-slate-800"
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
