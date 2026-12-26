from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Dict, List, Optional

import mne
import numpy as np
import pandas as pd


def inspect_eeg_header(file_path: Path, filename: str, expected_channels: List[str]) -> Dict[str, Any]:
    """Low-RAM header check for EDF/BDF/FIF/NPY/CSV so the UI can confirm channel mapping."""
    ext = Path(filename).suffix.lower()
    if ext in {".edf", ".bdf"}:
        raw = mne.io.read_raw_edf(str(file_path), preload=False, verbose="ERROR") if ext == ".edf" else mne.io.read_raw_bdf(str(file_path), preload=False, verbose="ERROR")
        ch_names = list(raw.ch_names)
        sfreq = float(raw.info["sfreq"])
        dur_sec = float(raw.n_times / sfreq) if sfreq > 0 else 0.0
        n_epochs_est = int(dur_sec // 30)
        del raw
        gc.collect()
        matched = {ch: (ch if ch in ch_names else None) for ch in expected_channels}
        return {
            "modality": "eeg",
            "filename": filename,
            "file_type": ext.lstrip("."),
            "available_channels": ch_names,
            "suggested_mapping": matched,
            "all_matched": all(v is not None for v in matched.values()),
            "original_sfreq": sfreq,
            "duration_sec": round(dur_sec, 1),
            "estimated_epochs": n_epochs_est,
            "warnings": (
                [f"Will auto-resample from {sfreq:.0f} Hz -> 100 Hz before STFT."]
                if abs(sfreq - 100.0) > 1e-3 else []
            ),
        }
    if ext == ".fif":
        raw = mne.io.read_raw_fif(str(file_path), preload=False, verbose="ERROR")
        ch_names = list(raw.ch_names)
        sfreq = float(raw.info["sfreq"])
        dur_sec = float(raw.n_times / sfreq) if sfreq > 0 else 0.0
        matched = {ch: (ch if ch in ch_names else None) for ch in expected_channels}
        return {
            "modality": "eeg",
            "filename": filename,
            "file_type": "fif",
            "available_channels": ch_names,
            "suggested_mapping": matched,
            "all_matched": all(v is not None for v in matched.values()),
            "original_sfreq": sfreq,
            "duration_sec": round(dur_sec, 1),
            "estimated_epochs": int(dur_sec // 30),
            "warnings": [],
        }
    if ext == ".npy":
        arr = np.load(file_path, mmap_mode="r")
        if arr.ndim == 3:
            n_ep = int(arr.shape[0])
        else:
            n_ep = 1
        return {
            "modality": "eeg",
            "filename": filename,
            "file_type": "npy",
            "available_channels": expected_channels,
            "suggested_mapping": {ch: ch for ch in expected_channels},
            "all_matched": True,
            "original_sfreq": 100.0,
            "duration_sec": float(n_ep * 30),
            "estimated_epochs": n_ep,
            "warnings": ["Preprocessed NumPy array detected — verify channels follow F4-C4, C4-P4, P4-O2 order."],
        }
    # CSV fallback
    df = pd.read_csv(file_path, nrows=5)
    ch_names = list(df.columns)
    matched = {ch: (ch if ch in ch_names else (ch_names[i] if i < len(ch_names) else None)) for i, ch in enumerate(expected_channels)}
    return {
        "modality": "eeg",
        "filename": filename,
        "file_type": "csv",
        "available_channels": ch_names,
        "suggested_mapping": matched,
        "all_matched": all(v is not None for v in matched.values()),
        "original_sfreq": 100.0,
        "duration_sec": 0.0,
        "estimated_epochs": 1,
        "warnings": ["CSV EEG upload: confirm sampling rate (default 100 Hz) and 3-channel mapping."],
    }


def load_eeg_epochs(
    file_path: Path,
    filename: str,
    expected_channels: List[str],
    channel_mapping: Optional[Dict[str, str]] = None,
    l_freq: float = 0.5,
    h_freq: float = 30.0,
    target_sfreq: float = 100.0,
    epoch_sec: float = 30.0,
    start_epoch: int = 0,
    max_epochs: int = 20,
    csv_sfreq: Optional[float] = None,
) -> Dict[str, Any]:
    """Loads and preprocesses EEG into (N, 3, 3000) float32 matching Colab Block 4B."""
    ext = Path(filename).suffix.lower()
    warnings: List[str] = []
    mapping = channel_mapping or {ch: ch for ch in expected_channels}
    selected_src = [mapping[ch] for ch in expected_channels]

    if ext in {".edf", ".bdf", ".fif"}:
        header = (
            mne.io.read_raw_edf(str(file_path), preload=False, verbose="ERROR") if ext == ".edf"
            else mne.io.read_raw_bdf(str(file_path), preload=False, verbose="ERROR") if ext == ".bdf"
            else mne.io.read_raw_fif(str(file_path), preload=False, verbose="ERROR")
        )
        all_chs = list(header.ch_names)
        orig_sfreq = float(header.info["sfreq"])
        missing = [s for s in selected_src if s not in all_chs]
        if missing:
            raise ValueError(f"Requested EEG channels not found in file: {missing}")

        drop_chs = [c for c in all_chs if c not in selected_src]
        del header
        gc.collect()

        if ext == ".edf":
            raw = mne.io.read_raw_edf(str(file_path), exclude=drop_chs, preload=True, verbose="ERROR")
        elif ext == ".bdf":
            raw = mne.io.read_raw_bdf(str(file_path), exclude=drop_chs, preload=True, verbose="ERROR")
        else:
            raw = mne.io.read_raw_fif(str(file_path), preload=True, verbose="ERROR")
            raw.pick(selected_src)

        raw.reorder_channels(selected_src)

        # Slice time range first for fast live demo on huge overnight EDF files
        total_dur = float(raw.n_times / orig_sfreq)
        total_possible = int(total_dur // epoch_sec)
        if total_possible == 0:
            raise ValueError(f"Recording too short ({total_dur:.1f}s); need at least {epoch_sec:.0f}s.")

        s_ep = max(0, min(start_epoch, total_possible - 1))
        e_ep = min(total_possible, s_ep + max(1, max_epochs))
        # Pad 5s margin around filter window to reduce edge artifacts
        margin = 5.0
        tmin = max(0.0, s_ep * epoch_sec - margin)
        tmax = min(total_dur, e_ep * epoch_sec + margin)
        raw.crop(tmin=tmin, tmax=tmax)

        raw.filter(l_freq=l_freq, h_freq=h_freq, fir_design="firwin", n_jobs=1, verbose="ERROR")
        if abs(orig_sfreq - target_sfreq) > 1e-3:
            raw.resample(sfreq=target_sfreq, n_jobs=1, verbose="ERROR")
            warnings.append(f"Auto-resampled from {orig_sfreq:.0f} Hz to {target_sfreq:.0f} Hz.")

        # Trim back to exact epoch window
        offset = (s_ep * epoch_sec) - tmin
        target_len = (e_ep - s_ep) * epoch_sec
        raw.crop(tmin=offset, tmax=min(raw.times[-1], offset + target_len))

        epochs = mne.make_fixed_length_epochs(raw, duration=epoch_sec, preload=True, verbose="ERROR")
        X = epochs.get_data().astype(np.float32)
        del raw, epochs
        gc.collect()

        # Trim/validate exact 3000 samples
        target_pts = int(round(target_sfreq * epoch_sec))
        if X.shape[2] > target_pts:
            X = X[:, :, :target_pts]
        if X.shape[1] != 3 or X.shape[2] != target_pts:
            raise ValueError(f"Unexpected EEG epoch shape {X.shape}; expected (N, 3, {target_pts}).")

        if mapping != {ch: ch for ch in expected_channels}:
            warnings.append(f"Custom channel mapping applied: {mapping}")

        return {
            "X": X,
            "epoch_indices": list(range(s_ep, s_ep + X.shape[0])),
            "total_epochs_in_file": total_possible,
            "original_sfreq": orig_sfreq,
            "warnings": warnings,
        }

    if ext == ".npy":
        arr = np.load(file_path).astype(np.float32)
        if arr.ndim == 2:
            if arr.shape == (3000, 3):
                arr = arr.T
            arr = arr[np.newaxis, :, :]
        elif arr.ndim == 3 and arr.shape[1] == 3000 and arr.shape[2] == 3:
            arr = np.transpose(arr, (0, 2, 1))
        if arr.shape[1:] != (3, 3000):
            raise ValueError(f"NumPy EEG shape {arr.shape} unsupported; expected (N, 3, 3000).")
        s_ep = max(0, min(start_epoch, arr.shape[0] - 1))
        e_ep = min(arr.shape[0], s_ep + max(1, max_epochs))
        X = arr[s_ep:e_ep]
        return {
            "X": X,
            "epoch_indices": list(range(s_ep, e_ep)),
            "total_epochs_in_file": int(arr.shape[0]),
            "original_sfreq": target_sfreq,
            "warnings": warnings,
        }

    # CSV fallback
    df = pd.read_csv(file_path)
    missing = [s for s in selected_src if s not in df.columns]
    if missing:
        raise ValueError(f"Columns not found in EEG CSV: {missing}")
    data = df[selected_src].apply(pd.to_numeric, errors="coerce").fillna(0.0).values.T.astype(np.float32)
    info = mne.create_info(ch_names=expected_channels, sfreq=float(csv_sfreq or target_sfreq), ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    raw.filter(l_freq=l_freq, h_freq=h_freq, fir_design="firwin", n_jobs=1, verbose="ERROR")
    if abs(raw.info["sfreq"] - target_sfreq) > 1e-3:
        raw.resample(sfreq=target_sfreq, n_jobs=1, verbose="ERROR")
        warnings.append(f"Auto-resampled CSV from {float(csv_sfreq or target_sfreq):.0f} Hz to {target_sfreq:.0f} Hz.")
    epochs = mne.make_fixed_length_epochs(raw, duration=epoch_sec, preload=True, verbose="ERROR")
    X = epochs.get_data().astype(np.float32)[:, :, :3000]
    s_ep = max(0, min(start_epoch, X.shape[0] - 1))
    e_ep = min(X.shape[0], s_ep + max(1, max_epochs))
    return {
        "X": X[s_ep:e_ep],
        "epoch_indices": list(range(s_ep, e_ep)),
        "total_epochs_in_file": int(X.shape[0]),
        "original_sfreq": float(csv_sfreq or target_sfreq),
        "warnings": warnings,
    }
