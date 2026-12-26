"""One-command smoke test to verify all 3 exported models load & predict offline."""
from pathlib import Path
import numpy as np
import pandas as pd

from backend.config import DEMO_DIR, ECG_DIR, CTS_DIR
from backend.model_registry import registry
from backend.pipelines.ecg_infer import run_ecg_inference
from backend.pipelines.cts_infer import run_cts_inference
from backend.pipelines.eeg_infer import run_eeg_inference


def main():
    print("=" * 60)
    print("BIOMEDICAL AI ECOSYSTEM — MODEL VERIFICATION")
    print("=" * 60)
    st = registry.load_all()

    for track in ("ecg", "cts", "eeg"):
        info = st["tracks"][track]
        print(f"\n[{track.upper()}] loaded={info['loaded']} | size={info['file_mb']} MB")
        if not info["loaded"]:
            print("  ERROR:", info["error"])
        else:
            print("  ARCH:", info["architecture"])

    # ECG smoke test
    if registry.ecg_model is not None:
        for cls_name in ("demo_ecg_class_0.csv", "demo_ecg_class_1.csv"):
            p = ECG_DIR / cls_name
            if not p.exists():
                p = DEMO_DIR / cls_name
            if p.exists():
                beat = pd.read_csv(p).values.astype(np.float32)
                res = run_ecg_inference(beat, registry.ecg_model, registry.ecg_config)
                print(f"  ECG {cls_name} -> {res['prediction']} ({res['confidence']*100:.2f}%) [{res['model_meta']['processing_ms']} ms]")

    # CTS smoke test
    if registry.cts_xgb is not None:
        p = CTS_DIR / "demo_cts_cases.csv"
        if not p.exists():
            p = DEMO_DIR / "demo_cts_cases.csv"
        if p.exists():
            df = pd.read_csv(p)
            for _, row in df.iterrows():
                exp = row.get("Expected_Severity", "?")
                vals = {c: row[c] for c in registry.cts_config["feature_columns"]}
                res = run_cts_inference(vals, registry.cts_xgb, registry.cts_rf, registry.cts_scaler, registry.cts_config)
                print(f"  CTS expected={exp} -> XGB={res['severity']} ({res['confidence']*100:.2f}%) | RF={res['rf_comparison']['prediction'] if res['rf_comparison'] else '-'}")

    # EEG smoke test (synthetic zero/sine clip checks pipeline shapes & scaling)
    if registry.eeg_model is not None:
        rng = np.random.default_rng(42)
        t = np.arange(3000) / 100.0
        synth = (np.sin(2 * np.pi * 10 * t)[None, None, :] * 2e-5 + rng.normal(0, 5e-6, (1, 3, 3000))).astype(np.float32)
        res = run_eeg_inference(synth, [0], registry.eeg_model, registry.eeg_scaler, registry.eeg_config)
        print(f"  EEG synthetic smoke test -> {res['prediction']} ({res['confidence']*100:.2f}%) [{res['model_meta']['processing_ms']} ms]")

    print("\nVerification finished!")


if __name__ == "__main__":
    main()
