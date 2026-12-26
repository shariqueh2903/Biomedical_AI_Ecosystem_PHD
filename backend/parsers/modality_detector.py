from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd

CTS_KEYS = {
    "age", "bmi", "nrs_pain", "csa_median_nerve",
    "pb_flexor_retinaculum", "symptom_duration", "thenar_weakness",
    "nocturnal_pain", "involved_side", "diabetes",
}
EEG_CHANNEL_HINTS = {"f4-c4", "c4-p4", "p4-o2", "f3-c3", "c3-p3", "p3-o1", "fpz-cz", "pz-oz"}


def detect_modality(file_path: Path, filename: str) -> Tuple[str, str]:
    """Returns (modality, reason) where modality is 'ecg', 'cts', 'eeg', or 'unknown'."""
    ext = Path(filename).suffix.lower()
    lower_name = filename.lower()

    if ext in {".edf", ".bdf", ".fif"}:
        return "eeg", f"Neurophysiology recording extension ({ext})"
    if ext in {".dat", ".hea"}:
        return "ecg", f"WFDB cardiac waveform format ({ext})"
    if ext in {".xlsx", ".xls"}:
        return "cts", f"Tabular clinical report format ({ext})"
    if ext == ".npy":
        import numpy as np
        arr = np.load(file_path, mmap_mode="r")
        if arr.ndim == 3 and 3000 in arr.shape:
            return "eeg", f"3D numpy EEG epoch tensor {arr.shape}"
        if arr.ndim == 2 and arr.shape == (3, 3000) or arr.shape == (3000, 3):
            return "eeg", f"2D single-epoch EEG array {arr.shape}"
        return "ecg", f"NumPy signal array {arr.shape}"
    if ext == ".pdf":
        if "ecg" in lower_name or "ekg" in lower_name or "holter" in lower_name:
            return "ecg", "Filename indicates ECG report PDF"
        return "cts", "Clinical lab/NCS report PDF (text OCR extraction)"
    if ext in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
        if "ecg" in lower_name or "ekg" in lower_name:
            return "ecg", "Filename indicates ECG strip image (assisted digitization)"
        return "cts", "Scanned clinical report image (offline OCR extraction)"
    if ext in {".csv", ".txt", ".tsv"}:
        try:
            sep = "\t" if ext == ".tsv" else ","
            df = pd.read_csv(file_path, sep=sep, nrows=5)
            cols_lower = {str(c).strip().lower() for c in df.columns}
            if len(cols_lower & CTS_KEYS) >= 2:
                return "cts", f"Detected CTS clinical columns: {sorted(cols_lower & CTS_KEYS)[:4]}"
            if len(cols_lower & EEG_CHANNEL_HINTS) >= 2 or len(df.columns) == 3:
                if "eeg" in lower_name or len(cols_lower & EEG_CHANNEL_HINTS) >= 2:
                    return "eeg", "Detected 3-channel EEG CSV columns"
            if len(df.columns) >= 100:
                return "ecg", f"Detected wide heartbeat waveform row ({len(df.columns)} points)"
            if "ecg" in lower_name or "beat" in lower_name:
                return "ecg", "Filename indicates ECG waveform"
            if "cts" in lower_name or "emg" in lower_name:
                return "cts", "Filename indicates CTS/EMG table"
            if "eeg" in lower_name or "sleep" in lower_name:
                return "eeg", "Filename indicates Sleep EEG data"
            if df.select_dtypes(include="number").shape[1] >= 1:
                return "ecg", "Numeric waveform file defaulted to ECG"
        except Exception:
            if "cts" in lower_name or "emg" in lower_name:
                return "cts", "Filename fallback"
            if "eeg" in lower_name:
                return "eeg", "Filename fallback"
            return "ecg", "Text waveform fallback"
    return "unknown", f"Unsupported file extension: {ext}"
