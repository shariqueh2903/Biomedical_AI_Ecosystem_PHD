from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd


def compute_cts_shap(
    xgb_model: Any,
    df_scaled: pd.DataFrame,
    df_raw: pd.DataFrame,
    feature_columns: List[str],
    class_idx: int,
    class_name: str,
) -> Dict[str, Any]:
    """Exact TreeSHAP using XGBoost native pred_contribs=True (no extra dependency needed!)."""
    contribs: np.ndarray | None = None
    base_val: float = 0.0
    method = "xgboost_native_treeshap"

    try:
        import xgboost as xgb
        dmat = xgb.DMatrix(df_scaled, feature_names=feature_columns)
        raw_c = xgb_model.get_booster().predict(dmat, pred_contribs=True)
        # Multi-class shape: (1, n_classes, n_features + 1)
        if raw_c.ndim == 3:
            cls_c = raw_c[0, class_idx, :]
        else:
            cls_c = raw_c[0, :]
        contribs = cls_c[:-1]
        base_val = float(cls_c[-1])
    except Exception:
        try:
            import shap
            method = "shap_tree_explainer"
            explainer = shap.TreeExplainer(xgb_model)
            sv = explainer.shap_values(df_scaled)
            if isinstance(sv, list):
                contribs = np.asarray(sv[class_idx][0])
                base_val = float(explainer.expected_value[class_idx])
            elif np.asarray(sv).ndim == 3:
                contribs = np.asarray(sv)[0, :, class_idx]
                base_val = float(np.asarray(explainer.expected_value)[class_idx])
            else:
                contribs = np.asarray(sv)[0]
                base_val = float(np.asarray(explainer.expected_value).ravel()[0])
        except Exception:
            method = "feature_importance_fallback"
            imp = getattr(xgb_model, "feature_importances_", np.zeros(len(feature_columns)))
            contribs = np.asarray(imp, dtype=np.float32)
            base_val = 0.0

    items = []
    for i, col in enumerate(feature_columns):
        val = float(contribs[i])
        items.append({
            "feature": col,
            "raw_value": float(df_raw.iloc[0, i]),
            "scaled_value": round(float(df_scaled.iloc[0, i]), 3),
            "contribution": round(val, 4),
            "direction": "increases_risk" if val >= 0 else "decreases_risk",
        })

    items.sort(key=lambda d: abs(d["contribution"]), reverse=True)
    return {
        "method": method,
        "target_class": class_name,
        "base_value_log_odds": round(base_val, 4),
        "final_log_odds": round(base_val + float(np.sum(contribs)), 4),
        "contributions": items,
    }
