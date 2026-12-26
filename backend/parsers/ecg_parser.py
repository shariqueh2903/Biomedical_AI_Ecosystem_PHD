from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, resample


def _extract_beats_from_continuous(sig: np.ndarray, sfreq: float, target_len: int = 140) -> np.ndarray:
    """Basic R-peak centered beat segmentation for continuous ECG recordings."""
    sig = sig.astype(np.float64)
    sig = np.nan_to_num(sig, nan=float(np.nanmedian(sig)))
    # Bandpass 0.5-40 Hz if sampling rate allows
    nyq = 0.5 * sfreq
    if sfreq > 100:
        b, a = butter(3, [0.5 / nyq, min(40.0, nyq - 1.0) / nyq], btype="band")
        filtered = filtfilt(b, a, sig)
    else:
        filtered = sig - np.mean(sig)

    # Rough R-peak detection (min 0.4s apart)
    min_dist = max(1, int(0.4 * sfreq))
    prom = max(np.std(filtered) * 0.8, 1e-6)
    peaks, _ = find_peaks(filtered, distance=min_dist, prominence=prom)
    if len(peaks) == 0:
        # Fallback: take centered window resampled
        seg = resample(filtered[: min(len(filtered), int(0.8 * sfreq))], target_len)
        return seg.reshape(1, target_len).astype(np.float32)

    half_pre = int(0.28 * sfreq)
    half_post = int(0.52 * sfreq)
    beats = []
    for p in peaks[:30]:  # cap preview/inference at 30 beats for fast live demo
        s0, s1 = p - half_pre, p + half_post
        if s0 >= 0 and s1 <= len(filtered):
            beat = resample(filtered[s0:s1], target_len)
            beats.append(beat)
    if not beats:
        seg = resample(filtered, target_len)
        beats.append(seg)
    return np.asarray(beats, dtype=np.float32)


def _digitize_ecg_image(image_path: Path, target_len: int = 140) -> np.ndarray:
    """Assisted best-effort digitization for clean ECG strip images (requires OpenCV)."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV (opencv-python) is not installed. Upload a CSV/TXT/NPY ECG file "
            "or install opencv-python for assisted image strip digitization."
        ) from exc

    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Could not read ECG image file.")

    # Adaptive dark-trace extraction (suppresses lighter grid lines)
    blur = cv2.GaussianBlur(img, (3, 3), 0)
    thresh = np.percentile(blur, 12)
    mask = blur <= thresh

    h, w = mask.shape
    trace = np.full(w, np.nan, dtype=np.float64)
    for x in range(w):
        ys = np.where(mask[:, x])[0]
        if len(ys) > 0:
            trace[x] = float(h - np.median(ys))

    valid = ~np.isnan(trace)
    if valid.sum() < 10:
        raise ValueError("Could not isolate a clear ECG waveform line from the image.")

    xs = np.arange(w)
    trace = np.interp(xs, xs[valid], trace[valid])
    trace = trace - np.mean(trace)
    std = np.std(trace)
    if std > 1e-6:
        trace = trace / std
    return resample(trace, target_len).reshape(1, target_len).astype(np.float32)


def parse_ecg_file(
    file_path: Path,
    filename: str,
    target_len: int = 140,
    sfreq: Optional[float] = None,
    has_label_last_col: bool = False,
) -> Dict[str, Any]:
    """Parses ECG files (.csv, .txt, .npy, .dat/.hea, or image) into (N, 140) raw float32 beats."""
    ext = Path(filename).suffix.lower()
    warnings: List[str] = []
    source_type = "digital"

    if ext in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
        beats = _digitize_ecg_image(file_path, target_len=target_len)
        source_type = "image_digitized"
        warnings.append(
            "Assisted image digitization used — trace quality and amplitude scaling may differ "
            "from native digital waveforms. Prefer CSV/WFDB for clinical-grade accuracy."
        )
    elif ext == ".npy":
        arr = np.load(file_path).astype(np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[:, :, 0]
        beats = _fit_ecg_beats(arr, target_len, sfreq, warnings)
    elif ext in {".dat", ".hea"}:
        try:
            import wfdb
            rec = wfdb.rdrecord(str(file_path.with_suffix("")))
            sig = rec.p_signal[:, 0]
            detected_fs = float(rec.fs)
            beats = _extract_beats_from_continuous(sig, sfreq or detected_fs, target_len=target_len)
            warnings.append(f"WFDB record segmented from lead '{rec.sig_name[0]}' at {detected_fs:.0f} Hz.")
        except ImportError as exc:
            raise RuntimeError(
                "WFDB package not installed. Install 'wfdb' or convert the record to CSV."
            ) from exc
    else:
        sep = "\t" if ext == ".tsv" else ","
        df = pd.read_csv(file_path, sep=sep)
        # Handle headerless single-column text
        if df.shape[1] == 1 and len(df) > 1:
            vals = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna().values.astype(np.float32)
            if len(vals) == target_len:
                beats = vals.reshape(1, target_len)
            else:
                beats = _extract_beats_from_continuous(vals, sfreq or 360.0, target_len=target_len)
                warnings.append(
                    f"Continuous 1-column signal ({len(vals)} pts) segmented around detected R-peaks "
                    f"(assumed {sfreq or 360.0:.0f} Hz)."
                )
        else:
            mat = df.apply(pd.to_numeric, errors="coerce").values.astype(np.float32)
            if has_label_last_col or mat.shape[1] == target_len + 1:
                warnings.append("Detected extra label column at end — excluded from model input.")
                mat = mat[:, :-1]
            # Drop empty rows
            valid_rows = ~np.isnan(mat).all(axis=1)
            mat = mat[valid_rows]
            mat = np.nan_to_num(mat, nan=0.0)
            beats = _fit_ecg_beats(mat, target_len, sfreq, warnings)

    if beats.shape[0] > 50:
        warnings.append(f"Uploaded {beats.shape[0]} beats; capping batch analysis to first 50 beats.")
        beats = beats[:50]

    return {
        "modality": "ecg",
        "filename": filename,
        "source_type": source_type,
        "beat_count": int(beats.shape[0]),
        "seq_len": int(beats.shape[1]),
        "beats": beats,
        "preview_waveform": [round(float(v), 5) for v in beats[0].tolist()],
        "warnings": warnings,
    }


def _fit_ecg_beats(mat: np.ndarray, target_len: int, sfreq: Optional[float], warnings: List[str]) -> np.ndarray:
    if mat.shape[1] == target_len:
        return mat.astype(np.float32)
    if mat.shape[0] == 1 and mat.shape[1] > target_len:
        warnings.append(
            f"Single row of {mat.shape[1]} pts resampled/segmented to {target_len} pts."
        )
        if mat.shape[1] <= target_len * 3:
            return resample(mat[0], target_len).reshape(1, target_len).astype(np.float32)
        return _extract_beats_from_continuous(mat[0], sfreq or 360.0, target_len=target_len)
    # Resample each row cleanly
    warnings.append(f"Input beat length {mat.shape[1]} resampled to match model input {target_len}.")
    out = np.asarray([resample(row, target_len) for row in mat], dtype=np.float32)
    return out
