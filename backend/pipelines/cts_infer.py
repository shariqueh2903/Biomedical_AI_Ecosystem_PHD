from __future__ import annotations

import time
from typing import Any, Dict

import numpy as np
import pandas as pd

from backend.cdss.triage_rules import build_cts_triage
from backend.xai.cts_xai import compute_cts_shap


def run_cts_inference(
    patient_values: Dict[str, Any],
    xgb_model: Any,
    rf_model: Any,
    scaler: Any,
    config: Dict[str, Any],
    threshold: float = 0.70,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    feature_columns = config["feature_columns"]
    numerical_features = config["numerical_features"]
    class_names = config["class_names"]
    meta = config.get("feature_meta", {})

    clean_row: Dict[str, float] = {}
    warnings = []
    for col in feature_columns:
        raw_val = patient_values.get(col)
        if raw_val is None or raw_val == "":
            m = meta.get(col, {})
            fallback = m.get("median") if m.get("type") == "number" else m.get("mode", 0.0)
            clean_row[col] = float(fallback)
            warnings.append(f"'{col}' missing — filled with training median/mode ({fallback}).")
        else:
            clean_row[col] = float(raw_val)

    # Check PB range warning
    pb_val = clean_row.get("PB_Flexor_Retinaculum", 0.3)
    if pb_val > 1.0:
        warnings.append(
            f"PB_Flexor_Retinaculum ({pb_val}) exceeds training range (0.10–0.50). Verify units!"
        )

    df_raw = pd.DataFrame([clean_row], columns=feature_columns)
    df_scaled = df_raw.copy()
    df_scaled[numerical_features] = scaler.transform(df_scaled[numerical_features])

    xgb_probs = xgb_model.predict_proba(df_scaled)[0]
    xgb_cls = int(np.argmax(xgb_probs))
    xgb_conf = float(xgb_probs[xgb_cls])

    rf_result = None
    if rf_model is not None:
        rf_probs = rf_model.predict_proba(df_scaled)[0]
        rf_cls = int(np.argmax(rf_probs))
        rf_result = {
            "prediction": class_names[rf_cls],
            "predicted_class": rf_cls,
            "confidence": round(float(rf_probs[rf_cls]), 4),
            "probabilities": {class_names[i]: round(float(rf_probs[i]), 4) for i in range(len(class_names))},
        }

    shap_data = compute_cts_shap(
        xgb_model=xgb_model,
        df_scaled=df_scaled,
        df_raw=df_raw,
        feature_columns=feature_columns,
        class_idx=xgb_cls,
        class_name=class_names[xgb_cls],
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    triage = build_cts_triage(
        severity_label=class_names[xgb_cls],
        confidence=xgb_conf,
        patient_values=clean_row,
        threshold=threshold,
    )

    return {
        "modality": "cts",
        "prediction": f"{class_names[xgb_cls]} CTS",
        "predicted_class": xgb_cls,
        "severity": class_names[xgb_cls],
        "confidence": round(xgb_conf, 4),
        "low_confidence": xgb_conf < threshold,
        "threshold_used": threshold,
        "probabilities": {class_names[i]: round(float(xgb_probs[i]), 4) for i in range(len(class_names))},
        "rf_comparison": rf_result,
        "models_agree": (rf_result is None) or (rf_result["predicted_class"] == xgb_cls),
        "patient_values": clean_row,
        "feature_meta": meta,
        "shap": shap_data,
        "warnings": warnings,
        "triage": triage,
        "model_meta": {
            "model_name": "XGBoost Classifier (cts_xgb_model.json)",
            "xgb_test_accuracy": config.get("xgb_test_accuracy"),
            "rf_test_accuracy": config.get("rf_test_accuracy"),
            "train_rows": config.get("train_count"),
            "test_rows": config.get("test_count"),
            "processing_ms": elapsed_ms,
        },
    }
