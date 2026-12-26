import type { AnalysisResult, DemoSample, HealthResponse, InspectResponse } from '../types';

const API_BASE = '/api';

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      msg = data.detail || msg;
    } catch {
      msg = (await res.text()) || msg;
    }
    throw new Error(msg);
  }
  return res.json();
}

export async function fetchHealth(): Promise<HealthResponse> {
  return handleJson<HealthResponse>(await fetch(`${API_BASE}/health`));
}

export async function reloadModels(): Promise<HealthResponse> {
  return handleJson<HealthResponse>(await fetch(`${API_BASE}/reload-models`, { method: 'POST' }));
}

export async function fetchDemoSamples(): Promise<{ samples: DemoSample[] }> {
  return handleJson(await fetch(`${API_BASE}/demo-samples`));
}

export async function loadDemoSample(sampleName: string): Promise<InspectResponse> {
  const fd = new FormData();
  fd.append('sample_name', sampleName);
  return handleJson<InspectResponse>(await fetch(`${API_BASE}/load-demo`, { method: 'POST', body: fd }));
}

export async function inspectFile(file: File, modalityHint: string = 'auto'): Promise<InspectResponse> {
  const fd = new FormData();
  fd.append('file', file);
  fd.append('modality_hint', modalityHint);
  return handleJson<InspectResponse>(await fetch(`${API_BASE}/inspect`, { method: 'POST', body: fd }));
}

export async function runEcgPredict(payload: {
  file_token: string;
  sfreq?: number | null;
  threshold: number;
}): Promise<AnalysisResult> {
  return handleJson<AnalysisResult>(
    await fetch(`${API_BASE}/predict/ecg`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    })
  );
}

export async function runCtsPredict(payload: {
  values: Record<string, number | string>;
  threshold: number;
}): Promise<AnalysisResult> {
  return handleJson<AnalysisResult>(
    await fetch(`${API_BASE}/predict/cts`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    })
  );
}

export async function runEegPredict(payload: {
  file_token: string;
  channel_mapping?: Record<string, string>;
  start_epoch: number;
  max_epochs: number;
  focus_pos: number;
  csv_sfreq?: number | null;
  threshold: number;
}): Promise<AnalysisResult> {
  return handleJson<AnalysisResult>(
    await fetch(`${API_BASE}/predict/eeg`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    })
  );
}

export async function downloadPdfReport(result: AnalysisResult, patientRef: string): Promise<void> {
  const res = await fetch(`${API_BASE}/report/pdf`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ result, patient_ref: patientRef || 'DEMO-PATIENT' }),
  });
  if (!res.ok) throw new Error('Failed to generate PDF report.');
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `BiomedAI_${result.modality.toUpperCase()}_${patientRef || 'DEMO'}.pdf`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}
