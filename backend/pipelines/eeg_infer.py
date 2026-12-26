from __future__ import annotations

import time
from typing import Any, Dict, List

import numpy as np
from scipy import signal

from backend.cdss.triage_rules import build_eeg_triage
from backend.xai.eeg_xai import compute_eeg_band_power, compute_eeg_heatmap


def run_eeg_inference(
    X_raw_epochs: np.ndarray,
    epoch_indices: List[int],
    model: Any,
    scaler: Any,
    config: Dict[str, Any],
    threshold: float = 0.85,
    focus_pos: int = 0,
) -> Dict[str, Any]:
    """Matches Sleep_Disorder_2nd _Code.ipynb Cell 6 & Cell 11 preprocessing exactly."""
    t0 = time.perf_counter()
    class_names = config["class_names"]
    sfreq = float(config.get("sfreq", 100.0))
    nperseg = int(config.get("nperseg", 128))
    noverlap = int(config.get("noverlap", 64))
    eps = float(config.get("epsilon", 1e-10))
    channels = config.get("brain_channels", ["F4-C4", "C4-P4", "P4-O2"])

    n_epochs = X_raw_epochs.shape[0]
    # Exact Cell 6 scaling: reshape (N, 3*3000) -> scaler.transform -> reshape (N, 3, 3000) -> transpose (N, 3000, 3)
    X_2d = X_raw_epochs.reshape(n_epochs, -1)
    X_scaled = scaler.transform(X_2d).reshape(X_raw_epochs.shape)
    X_keras = np.transpose(X_scaled, (0, 2, 1)).astype(np.float32)

    # Exact Cell 11 STFT conversion (SciPy default Tukey(0.25) window!)
    f_axis, t_axis, _ = signal.spectrogram(X_keras[0, :, 0], fs=sfreq, nperseg=nperseg, noverlap=noverlap)
    n_freqs, n_times, n_channels = len(f_axis), len(t_axis), X_keras.shape[2]
    X_spec = np.zeros((n_epochs, n_freqs, n_times, n_channels), dtype=np.float32)

    for c in range(n_channels):
        _, _, Sxx = signal.spectrogram(X_keras[:, :, c], fs=sfreq, nperseg=nperseg, noverlap=noverlap, axis=1)
        X_spec[:, :, :, c] = 10.0 * np.log10(Sxx + eps)

    probs = model.predict(X_spec, verbose=0)  # (N, 4)
    preds = np.argmax(probs, axis=1)

    timeline: List[Dict[str, Any]] = []
    for i in range(n_epochs):
        cls = int(preds[i])
        conf = float(probs[i, cls])
        timeline.append({
            "pos": i,
            "epoch_index": epoch_indices[i],
            "time_start_sec": int(epoch_indices[i] * 30),
            "predicted_class": cls,
            "label": class_names[cls],
            "confidence": round(conf, 4),
            "probabilities": {class_names[k]: round(float(probs[i, k]), 4) for k in range(len(class_names))},
        })

    # Recording-level distribution & dominant condition
    counts = {class_names[k]: int(np.sum(preds == k)) for k in range(len(class_names))}
    avg_probs = probs.mean(axis=0)
    dom_cls = int(np.argmax(avg_probs))
    dom_conf = float(avg_probs[dom_cls])

    f_pos = max(0, min(focus_pos, n_epochs - 1))
    focus_cls = int(preds[f_pos])
    focus_conf = float(probs[f_pos, focus_cls])

    # XAI on focus epoch
    heatmap_2d = compute_eeg_heatmap(model, X_spec[f_pos], target_class=focus_cls)
    # Average spectrogram across the 3 channels for clean UI display
    spec_avg = X_spec[f_pos].mean(axis=-1)
    band_power = compute_eeg_band_power(X_raw_epochs[f_pos], sfreq=sfreq)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    triage = build_eeg_triage(
        predicted_class=dom_cls if n_epochs > 1 else focus_cls,
        confidence=dom_conf if n_epochs > 1 else focus_conf,
        class_counts=counts,
        total_epochs=n_epochs,
        threshold=threshold,
    )

    return {
        "modality": "eeg",
        "prediction": class_names[dom_cls if n_epochs > 1 else focus_cls],
        "predicted_class": dom_cls if n_epochs > 1 else focus_cls,
        "severity": (
            "Healthy / Normal Pattern"
            if (dom_cls if n_epochs > 1 else focus_cls) == 0
            else f"{class_names[dom_cls if n_epochs > 1 else focus_cls]} Pattern Detected"
        ),
        "confidence": round(dom_conf if n_epochs > 1 else focus_conf, 4),
        "low_confidence": (dom_conf if n_epochs > 1 else focus_conf) < threshold,
        "threshold_used": threshold,
        "probabilities": {
            class_names[k]: round(float(avg_probs[k] if n_epochs > 1 else probs[f_pos, k]), 4)
            for k in range(len(class_names))
        },
        "epoch_counts": counts,
        "timeline": timeline,
        "focus_epoch": {
            "pos": f_pos,
            "epoch_index": epoch_indices[f_pos],
            "label": class_names[focus_cls],
            "confidence": round(focus_conf, 4),
            "frequencies_hz": [round(float(v), 2) for v in f_axis.tolist()],
            "times_sec": [round(float(v), 2) for v in t_axis.tolist()],
            "spectrogram_db": [[round(float(v), 2) for v in row] for row in spec_avg.tolist()],
            "heatmap": [[round(float(v), 3) for v in row] for row in heatmap_2d.tolist()],
            "band_power": band_power,
            "raw_ch0_preview": [round(float(v), 6) for v in X_scaled[f_pos, 0, ::6].tolist()],  # 500 pts for crisp preview
            "channels": channels,
        },
        "triage": triage,
        "model_meta": {
            "model_name": "Sleep 2D-CNN (spectrogram_sleep_model.keras)",
            "params": config.get("actual_params"),
            "fp32_mb": config.get("actual_fp32_mb"),
            "padding": config.get("actual_padding"),
            "stft_window": config.get("window", "scipy_default_tukey_0.25"),
            "nperseg": nperseg,
            "noverlap": noverlap,
            "input_shape": config.get("input_shape"),
            "processing_ms": elapsed_ms,
        },
    }
