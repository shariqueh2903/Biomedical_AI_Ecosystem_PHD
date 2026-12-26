export type Modality = 'ecg' | 'cts' | 'eeg';

export interface TrackStatus {
  loaded: boolean;
  rf_loaded?: boolean;
  error?: string | null;
  file_mb?: number | null;
  architecture?: string | null;
  note?: string | null;
  config?: Record<string, any> | null;
}

export interface HealthResponse {
  offline_mode: boolean;
  loaded_at: string | null;
  tracks: Record<Modality, TrackStatus>;
}

export interface DemoSample {
  name: string;
  modality: Modality;
  size_bytes: number;
}

export interface FeatureMeta {
  type: 'number' | 'category';
  min?: number;
  max?: number;
  median?: number;
  values?: (number | string)[];
  mode?: number | string;
}

export interface InspectResponse {
  file_token: string;
  modality: Modality;
  detect_reason: string;
  preview: any;
}

export interface TriageInfo {
  status: string;
  urgency: string;
  recommendations: string[];
  disclaimer: string;
}

export interface BaseResult {
  modality: Modality;
  prediction: string;
  predicted_class: number;
  severity: string;
  confidence: number;
  low_confidence: boolean;
  threshold_used: number;
  probabilities: Record<string, number>;
  triage: TriageInfo;
  warnings?: string[];
  model_meta: Record<string, any>;
}

export interface EcgResult extends BaseResult {
  modality: 'ecg';
  source_type?: string;
  focus_beat_index: number;
  waveform_raw: number[];
  waveform_normalized: number[];
  saliency: number[];
  beat_results: {
    index: number;
    predicted_class: number;
    label: string;
    confidence: number;
    probabilities: Record<string, number>;
    raw_5unit_probs: number[];
  }[];
  stats: Record<string, number>;
}

export interface ShapItem {
  feature: string;
  raw_value: number;
  scaled_value: number;
  contribution: number;
  direction: 'increases_risk' | 'decreases_risk';
}

export interface CtsResult extends BaseResult {
  modality: 'cts';
  rf_comparison?: {
    prediction: string;
    predicted_class: number;
    confidence: number;
    probabilities: Record<string, number>;
  } | null;
  models_agree: boolean;
  patient_values: Record<string, number>;
  feature_meta: Record<string, FeatureMeta>;
  shap: {
    method: string;
    target_class: string;
    base_value_log_odds: number;
    final_log_odds: number;
    contributions: ShapItem[];
  };
}

export interface EegTimelineItem {
  pos: number;
  epoch_index: number;
  time_start_sec: number;
  predicted_class: number;
  label: string;
  confidence: number;
  probabilities: Record<string, number>;
}

export interface EegResult extends BaseResult {
  modality: 'eeg';
  epoch_counts: Record<string, number>;
  total_epochs_in_file: number;
  original_sfreq: number;
  timeline: EegTimelineItem[];
  focus_epoch: {
    pos: number;
    epoch_index: number;
    label: string;
    confidence: number;
    frequencies_hz: number[];
    times_sec: number[];
    spectrogram_db: number[][];
    heatmap: number[][];
    band_power: Record<string, number>;
    raw_ch0_preview: number[];
    channels: string[];
  };
}

export type AnalysisResult = EcgResult | CtsResult | EegResult;
