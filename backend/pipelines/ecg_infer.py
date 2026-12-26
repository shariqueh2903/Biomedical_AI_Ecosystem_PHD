from __future__ import annotations

import time
from typing import Any, Dict, List

import numpy as np

from backend.cdss.triage_rules import build_ecg_triage
from backend.xai.ecg_xai import compute_ecg_saliency


def run_ecg_inference(
    beats: np.ndarray,
    model: Any,
    config: Dict[str, Any],
    threshold: float = 0.75,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    data_min = float(config["data_min"])
    data_max = float(config["data_max"])
    denom = max(data_max - data_min, 1e-8)

    # Exact global min-max normalization matching final_major_project_(ecg_signal).py
    norm_beats = (beats.astype(np.float32) - data_min) / denom
    x_in = norm_beats[:, :, np.newaxis]

    probs_all = model.predict(x_in, verbose=0)  # shape (N, 5)
    # Dataset labels were 0=Normal, 1=Abnormal (units 2..4 trained as ~0)
    binary_probs = probs_all[:, :2]
    row_sums = np.clip(binary_probs.sum(axis=1, keepdims=True), 1e-8, None)
    binary_norm = binary_probs / row_sums

    pred_classes = np.argmax(binary_norm, axis=1)
    class_labels = ["Normal Beat", "Abnormal Beat"]

    beat_results: List[Dict[str, Any]] = []
    for i in range(len(beats)):
        cls = int(pred_classes[i])
        conf = float(binary_norm[i, cls])
        beat_results.append({
            "index": i,
            "predicted_class": cls,
            "label": class_labels[cls],
            "confidence": round(conf, 4),
            "probabilities": {
                "Normal Beat": round(float(binary_norm[i, 0]), 4),
                "Abnormal Beat": round(float(binary_norm[i, 1]), 4),
            },
            "raw_5unit_probs": [round(float(p), 5) for p in probs_all[i].tolist()],
        })

    # Overall summary
    abnormal_count = int(np.sum(pred_classes == 1))
    normal_count = int(np.sum(pred_classes == 0))
    overall_cls = 1 if abnormal_count > 0 else 0
    # Focus XAI on first abnormal beat if present, else beat 0
    focus_idx = int(np.where(pred_classes == 1)[0][0]) if abnormal_count > 0 else 0
    focus_conf = float(binary_norm[focus_idx, pred_classes[focus_idx]])

    saliency = compute_ecg_saliency(model, x_in[focus_idx], target_class=int(pred_classes[focus_idx]))
    focus_wave = norm_beats[focus_idx]
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    # Simple waveform descriptors
    peak_idx = int(np.argmax(focus_wave))
    trough_idx = int(np.argmin(focus_wave))
    stats = {
        "normalized_min": round(float(np.min(focus_wave)), 4),
        "normalized_max": round(float(np.max(focus_wave)), 4),
        "peak_to_peak": round(float(np.max(focus_wave) - np.min(focus_wave)), 4),
        "peak_position": peak_idx,
        "trough_position": trough_idx,
        "normal_beats": normal_count,
        "abnormal_beats": abnormal_count,
        "abnormal_ratio_pct": round(abnormal_count / len(beats) * 100.0, 1),
    }

    triage = build_ecg_triage(
        overall_cls=overall_cls,
        confidence=focus_conf,
        abnormal_count=abnormal_count,
        total_beats=len(beats),
        threshold=threshold,
    )

    return {
        "modality": "ecg",
        "prediction": class_labels[overall_cls],
        "predicted_class": overall_cls,
        "severity": "Normal" if overall_cls == 0 else ("Flagged (Multiple Beats)" if abnormal_count > 1 else "Abnormal (Review)"),
        "confidence": round(focus_conf, 4),
        "low_confidence": focus_conf < threshold,
        "threshold_used": threshold,
        "probabilities": beat_results[focus_idx]["probabilities"],
        "focus_beat_index": focus_idx,
        "waveform_raw": [round(float(v), 5) for v in beats[focus_idx].tolist()],
        "waveform_normalized": [round(float(v), 5) for v in focus_wave.tolist()],
        "saliency": [round(float(v), 4) for v in saliency],
        "beat_results": beat_results,
        "stats": stats,
        "triage": triage,
        "model_meta": {
            "model_name": "ECG 1D-CNN (ecg_model.keras)",
            "params": config.get("params"),
            "fp32_mb": config.get("fp32_mb"),
            "test_accuracy": config.get("test_accuracy"),
            "input_shape": config.get("input_shape"),
            "processing_ms": elapsed_ms,
        },
    }
