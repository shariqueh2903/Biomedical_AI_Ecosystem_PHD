from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.signal import welch


def compute_eeg_heatmap(model, x_spec_single: np.ndarray, target_class: int, steps: int = 8) -> np.ndarray:
    """Fast Integrated Gradients attribution over (65, 45, 3) spectrogram -> (65, 45) normalized 0..1."""
    try:
        import tensorflow as tf
        x = tf.convert_to_tensor(x_spec_single, dtype=tf.float32)
        baseline = tf.zeros_like(x)
        alphas = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)
        interp = tf.stack([baseline + a * (x - baseline) for a in alphas], axis=0)
        with tf.GradientTape() as tape:
            tape.watch(interp)
            preds = model(interp, training=False)
            scores = preds[:, target_class]
        grads = tape.gradient(scores, interp)
        if grads is not None:
            avg_grad = tf.reduce_mean(grads, axis=0)
            ig = tf.abs((x - baseline) * avg_grad)
            heat = tf.reduce_mean(ig, axis=-1).numpy()
            mx = float(np.max(heat))
            if mx > 1e-8:
                return (heat / mx).astype(np.float32)
    except Exception:
        pass

    # Fallback: energy map normalized 0..1
    e = np.mean(x_spec_single, axis=-1)
    e = e - np.min(e)
    mx = float(np.max(e))
    return (e / mx if mx > 1e-8 else np.zeros_like(e)).astype(np.float32)


def compute_eeg_band_power(epoch_3x3000: np.ndarray, sfreq: float = 100.0) -> Dict[str, float]:
    """Computes relative EEG power percentages in Delta, Theta, Alpha, Sigma, Beta bands."""
    bands = {
        "Delta (0.5-4 Hz)": (0.5, 4.0),
        "Theta (4-8 Hz)": (4.0, 8.0),
        "Alpha (8-12 Hz)": (8.0, 12.0),
        "Sigma/Spindle (12-15 Hz)": (12.0, 15.0),
        "Beta (15-30 Hz)": (15.0, 30.0),
    }
    freqs, psd = welch(epoch_3x3000, fs=sfreq, nperseg=256, axis=1)
    mean_psd = psd.mean(axis=0)
    total_mask = (freqs >= 0.5) & (freqs <= 30.0)
    _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    total_power = float(_trapz(mean_psd[total_mask], freqs[total_mask]))
    if total_power <= 1e-18:
        return {k: 0.0 for k in bands}
    out: Dict[str, float] = {}
    for name, (f0, f1) in bands.items():
        mask = (freqs >= f0) & (freqs < f1 if f1 < 30.0 else freqs <= f1)
        bp = float(_trapz(mean_psd[mask], freqs[mask]))
        out[name] = round(bp / total_power * 100.0, 1)
    return out
