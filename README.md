# Biomedical AI Offline Ecosystem

Offline, single-laptop diagnostic showcase for **Avinash Khemraj Ikhar's Ph.D. Defense (Kalinga University, 2026)** — uniting all three trained model brains (**ECG**, **EMG / CTS**, **Sleep EEG**) inside a FastAPI + React (Vite/TS) web app running locally on `http://127.0.0.1:8000` with zero cloud calls.

## 1. Folder Structure
```text
Biomed_AI_Ecosystem/
├── backend/
│   ├── models_store/
│   │   ├── exported_ecg/     <- Copy from Drive: Biomed_Exports/exported_ecg/
│   │   ├── exported_cts/     <- Copy from Drive: Biomed_Exports/exported_cts/
│   │   └── exported_eeg/     <- Copy from Drive: Sleep_Disorder_EEG_Project/exported_eeg/
│   ├── parsers/              <- Auto-detect, ECG CSV/WFDB/strip, CTS CSV/XLSX/PDF/OCR, EEG EDF/FIF/NPY
│   ├── pipelines/            <- Exact Colab preprocessing & inference
│   ├── xai/                  <- ECG Gradient Saliency, CTS exact TreeSHAP, EEG Integrated Gradients + band power
│   ├── cdss/                 <- Clinical triage rules + offline ReportLab PDF report
│   ├── main.py               <- FastAPI server + static React dist hosting
│   └── verify_models.py      <- Smoke test for all 3 tracks
├── frontend/                 <- React + Vite + TypeScript + Tailwind (zero external CDN dependencies)
├── demo_samples/             <- Bundled ECG & CTS real test samples (add 1-2 trimmed .edf clips here!)
├── setup_windows.bat         <- One-time online setup + build + model verification
└── Start_Biomedical_AI.bat   <- Double-click offline presentation launcher
```

## 2. Exact Files to Copy from Google Drive
1. **`Biomed_Exports/exported_ecg/`** → `backend/models_store/exported_ecg/`
   - `ecg_model.keras`
   - `ecg_config.json`
2. **`Biomed_Exports/exported_cts/`** → `backend/models_store/exported_cts/`
   - `cts_xgb_model.json` (and optional `cts_xgb_model.joblib`)
   - `cts_rf_model.joblib`
   - `cts_scaler.joblib`
   - `cts_config.json`
3. **`Sleep_Disorder_EEG_Project/exported_eeg/`** → `backend/models_store/exported_eeg/`
   - `spectrogram_sleep_model.keras`
   - `eeg_scaler.joblib`
   - `eeg_config.json`

*(Optional for live EEG demo speed: copy 1–2 CAP Sleep `.edf` files like `n1.edf`, `ins1.edf`, or `sdb1.edf` into `demo_samples/` so they appear as one-click demo buttons on the home screen!)*

## 3. One-Time Setup (Windows, Internet ON)
- Prerequisites: **Python 3.10 or 3.11** (added to PATH) and **Node.js LTS (18+)**.
- Double-click **`setup_windows.bat`**.
- Wait until **`verify_models.py`** prints `[ECG] loaded=True`, `[CTS] loaded=True`, `[EEG] loaded=True` along with real demo predictions.

### Optional Add-Ons (Install only if demonstrating scanned PDF/images or WFDB)
```bat
.venv\Scripts\activate.bat
pip install opencv-python pytesseract wfdb shap
```
*(Note: CTS **exact TreeSHAP** already works without installing `shap`, using XGBoost's native `pred_contribs=True`!)*

## 4. Offline Presentation Day (Airplane Mode!)
1. Turn **Wi-Fi OFF** to prove 100% offline/HIPAA-GDPR-style local execution.
2. Double-click **`Start_Biomedical_AI.bat`**.
3. Browser automatically opens **`http://127.0.0.1:8000`**.
4. Demonstrate:
   - **ECG:** Click `Try Normal Beat` / `Try Abnormal Beat` (or drop any CSV beat) → view waveform + red gradient attribution + PDF export.
   - **CTS:** Click `Load Demo Cases` (Mild / Moderate / Severe) or `+ Manual Entry Form` → view XGBoost vs. Random Forest cross-check + interactive TreeSHAP contribution chart + PDF export.
   - **Sleep EEG:** Drop any `.edf` file → confirm auto-mapped `F4-C4, C4-P4, P4-O2` channels & `512 Hz → 100 Hz` resampling → click epoch timeline bars to inspect STFT log-dB spectrogram, Integrated Gradients focus map, and Delta/Theta/Alpha/Sigma/Beta band power!

## 5. Important Model Notes (For Viva Transparency)
- **ECG (`ecg_model.keras`):** Trained on `4,997` 140-pt beats (`0 = Normal`, `1 = Abnormal`, `99.10%` test acc). Global min-max normalization (`-7.0904` to `7.4021`) is applied automatically.
- **CTS (`cts_xgb_model.json` / `cts_rf_model.joblib`):** Trained on `N = 1,037` rows (`829` train / `208` test; XGB **`94.71%`**, RF **`93.27%`**). Note that **`PB_Flexor_Retinaculum`** in the training CSV is **`0.10–0.50`** (cm/ratio scale — the UI warns if someone enters a value `> 1.0`).
- **Sleep EEG (`spectrogram_sleep_model.keras`):** Matches the notebook's `StandardScaler` (9,000 flattened features) and SciPy default `signal.spectrogram(..., nperseg=128, noverlap=64)` (`Tukey 0.25` window, `1e-10` epsilon) to avoid train-inference mismatch. The `.keras` file automatically loads its exact saved architecture (`padding='same'`, `750,148` params).
- **Disclaimer:** Research decision-support prototype only — final diagnosis requires a qualified clinician.
