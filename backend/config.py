from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
MODELS_DIR = BASE_DIR / "models_store"
ECG_DIR = MODELS_DIR / "exported_ecg"
CTS_DIR = MODELS_DIR / "exported_cts"
EEG_DIR = MODELS_DIR / "exported_eeg"
DEMO_DIR = PROJECT_ROOT / "demo_samples"
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
TEMP_DIR = BASE_DIR / "temp_uploads"

TEMP_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_THRESHOLDS = {
    "ecg": 0.75,
    "cts": 0.70,
    "eeg": 0.85,
}
