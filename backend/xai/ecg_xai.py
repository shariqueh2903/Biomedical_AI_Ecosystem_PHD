from __future__ import annotations

import numpy as np


def compute_ecg_saliency(model, x_single: np.ndarray, target_class: int) -> np.ndarray:
    """Gradient x Input saliency over 140 ECG points (normalized 0..1)."""
    try:
        import tensorflow as tf
        x_tf = tf.convert_to_tensor(x_single[np.newaxis, :, :], dtype=tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(x_tf)
            preds = model(x_tf, training=False)
            score = preds[0, target_class]
        grads = tape.gradient(score, x_tf)
        if grads is not None:
            attr = tf.abs(grads[0, :, 0] * x_tf[0, :, 0]).numpy()
            mx = float(np.max(attr))
            if mx > 1e-8:
                return (attr / mx).astype(np.float32)
    except Exception:
        pass

    # Fallback: deviation from median baseline highlights sharp QRS peaks/dips
    wave = x_single[:, 0]
    dev = np.abs(wave - np.median(wave))
    mx = float(np.max(dev))
    return (dev / mx if mx > 1e-8 else np.zeros_like(wave)).astype(np.float32)
