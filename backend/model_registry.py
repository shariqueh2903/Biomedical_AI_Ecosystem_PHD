from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np

from backend.config import CTS_DIR, ECG_DIR, EEG_DIR


class ModelRegistry:
    """Loads and holds all three trained model brains in RAM for offline inference."""

    def __init__(self) -> None:
        self.ecg_model: Any = None
        self.ecg_config: Optional[Dict[str, Any]] = None
        self.ecg_error: Optional[str] = None
        self.ecg_file_mb: Optional[float] = None

        self.cts_xgb: Any = None
        self.cts_rf: Any = None
        self.cts_scaler: Any = None
        self.cts_config: Optional[Dict[str, Any]] = None
        self.cts_error: Optional[str] = None
        self.cts_file_mb: Optional[float] = None

        self.eeg_model: Any = None
        self.eeg_scaler: Any = None
        self.eeg_config: Optional[Dict[str, Any]] = None
        self.eeg_error: Optional[str] = None
        self.eeg_file_mb: Optional[float] = None

        self.loaded_at: Optional[str] = None

    def _read_json(self, path: Path) -> Dict[str, Any]:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _file_mb(self, path: Path) -> float:
        return round(path.stat().st_size / (1024 ** 2), 2)

    def load_all(self) -> Dict[str, Any]:
        self._load_ecg()
        self._load_cts()
        self._load_eeg()
        self.loaded_at = time.strftime("%Y-%m-%d %H:%M:%S")
        return self.status()

    def _load_ecg(self) -> None:
        self.ecg_error = None
        model_path = ECG_DIR / "ecg_model.keras"
        cfg_path = ECG_DIR / "ecg_config.json"
        if not model_path.exists() or not cfg_path.exists():
            missing = [p.name for p in (model_path, cfg_path) if not p.exists()]
            self.ecg_error = f"Missing in exported_ecg/: {', '.join(missing)}"
            return
        try:
            import tensorflow as tf
            self.ecg_config = self._read_json(cfg_path)
            self.ecg_model = tf.keras.models.load_model(str(model_path), compile=False)
            self.ecg_file_mb = self._file_mb(model_path)
        except Exception as exc:
            self.ecg_model = None
            self.ecg_error = f"Failed to load ECG model: {exc}"

    def _load_cts(self) -> None:
        self.cts_error = None
        xgb_json = CTS_DIR / "cts_xgb_model.json"
        xgb_joblib = CTS_DIR / "cts_xgb_model.joblib"
        rf_path = CTS_DIR / "cts_rf_model.joblib"
        scaler_path = CTS_DIR / "cts_scaler.joblib"
        cfg_path = CTS_DIR / "cts_config.json"

        missing = [p.name for p in (scaler_path, cfg_path) if not p.exists()]
        if not xgb_json.exists() and not xgb_joblib.exists():
            missing.append("cts_xgb_model.json")
        if missing:
            self.cts_error = f"Missing in exported_cts/: {', '.join(missing)}"
            return

        try:
            from xgboost import XGBClassifier
            self.cts_config = self._read_json(cfg_path)
            self.cts_scaler = joblib.load(scaler_path)

            if xgb_json.exists():
                xgb = XGBClassifier()
                xgb.load_model(str(xgb_json))
                self.cts_xgb = xgb
                self.cts_file_mb = self._file_mb(xgb_json)
            else:
                self.cts_xgb = joblib.load(xgb_joblib)
                self.cts_file_mb = self._file_mb(xgb_joblib)

            if rf_path.exists():
                self.cts_rf = joblib.load(rf_path)
        except Exception as exc:
            self.cts_xgb = None
            self.cts_error = f"Failed to load CTS model: {exc}"

    def _load_eeg(self) -> None:
        self.eeg_error = None
        model_path = EEG_DIR / "spectrogram_sleep_model.keras"
        scaler_path = EEG_DIR / "eeg_scaler.joblib"
        cfg_path = EEG_DIR / "eeg_config.json"

        missing = [p.name for p in (model_path, scaler_path, cfg_path) if not p.exists()]
        if missing:
            self.eeg_error = f"Missing in exported_eeg/: {', '.join(missing)}"
            return

        try:
            import tensorflow as tf
            self.eeg_config = self._read_json(cfg_path)
            self.eeg_scaler = joblib.load(scaler_path)
            self.eeg_model = tf.keras.models.load_model(str(model_path), compile=False)
            self.eeg_file_mb = self._file_mb(model_path)

            # Reconcile actual Keras architecture padding with config note
            actual_params = int(self.eeg_model.count_params())
            self.eeg_config["actual_params"] = actual_params
            self.eeg_config["actual_fp32_mb"] = round(actual_params * 4 / (1024 ** 2), 2)
            self.eeg_config["actual_padding"] = "same" if actual_params > 500_000 else "valid"
        except Exception as exc:
            self.eeg_model = None
            self.eeg_error = f"Failed to load EEG model: {exc}"

    def status(self) -> Dict[str, Any]:
        return {
            "offline_mode": True,
            "loaded_at": self.loaded_at,
            "tracks": {
                "ecg": {
                    "loaded": self.ecg_model is not None,
                    "error": self.ecg_error,
                    "file_mb": self.ecg_file_mb,
                    "config": self.ecg_config,
                    "architecture": (
                        f"1D-CNN {self.ecg_config.get('input_shape')} -> {self.ecg_config.get('output_units')} outputs"
                        if self.ecg_config else None
                    ),
                    "note": (
                        "Trained on binary ECG labels (0=Normal, 1=Abnormal) with 140-sample beat windows."
                        if self.ecg_config else None
                    ),
                },
                "cts": {
                    "loaded": self.cts_xgb is not None,
                    "rf_loaded": self.cts_rf is not None,
                    "error": self.cts_error,
                    "file_mb": self.cts_file_mb,
                    "config": self.cts_config,
                    "architecture": "XGBoost + Random Forest (11 clinical features, TreeSHAP)",
                },
                "eeg": {
                    "loaded": self.eeg_model is not None,
                    "error": self.eeg_error,
                    "file_mb": self.eeg_file_mb,
                    "config": self.eeg_config,
                    "architecture": (
                        (
                            f"2D-CNN STFT {self.eeg_config.get('input_shape')} "
                            f"({self.eeg_config['actual_params']:,} params, "
                            f"padding={self.eeg_config.get('actual_padding', '?')})"
                        )
                        if self.eeg_config and isinstance(self.eeg_config.get("actual_params"), int)
                        else (f"2D-CNN STFT {self.eeg_config.get('input_shape')}" if self.eeg_config else None)
                    ),
                },
            },
        }


registry = ModelRegistry()
