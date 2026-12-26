from __future__ import annotations

import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.cdss.pdf_report import generate_pdf_report
from backend.config import DEFAULT_THRESHOLDS, DEMO_DIR, FRONTEND_DIST, TEMP_DIR
from backend.model_registry import registry
from backend.parsers.cts_parser import parse_cts_file
from backend.parsers.ecg_parser import parse_ecg_file
from backend.parsers.eeg_parser import inspect_eeg_header, load_eeg_epochs
from backend.parsers.modality_detector import detect_modality
from backend.pipelines.cts_infer import run_cts_inference
from backend.pipelines.ecg_infer import run_ecg_inference
from backend.pipelines.eeg_infer import run_eeg_inference

# In-memory cache of uploaded temp files (cleared on server restart — offline privacy!)
UPLOAD_CACHE: Dict[str, Dict[str, Any]] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    registry.load_all()
    yield
    # Cleanup temporary uploaded patient files on exit
    for f in TEMP_DIR.glob("*"):
        try:
            f.unlink()
        except Exception:
            pass


app = FastAPI(title="Biomedical AI Offline Ecosystem", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _save_upload(upload: UploadFile) -> tuple[str, Path]:
    token = uuid.uuid4().hex[:12]
    safe_name = Path(upload.filename or "upload.bin").name
    dest = TEMP_DIR / f"{token}_{safe_name}"
    with open(dest, "wb") as out:
        shutil.copyfileobj(upload.file, out)
    UPLOAD_CACHE[token] = {"path": dest, "filename": safe_name}
    return token, dest


@app.get("/api/health")
def health():
    return registry.status()


@app.post("/api/reload-models")
def reload_models():
    return registry.load_all()


@app.get("/api/demo-samples")
def list_demo_samples():
    samples = []
    if DEMO_DIR.exists():
        for p in sorted(DEMO_DIR.iterdir()):
            if p.is_file():
                mod = "ecg" if "ecg" in p.name.lower() else ("cts" if "cts" in p.name.lower() else "eeg")
                samples.append({"name": p.name, "modality": mod, "size_bytes": p.stat().st_size})
    return {"samples": samples}


@app.post("/api/load-demo")
def load_demo(sample_name: str = Form(...)):
    src = DEMO_DIR / Path(sample_name).name
    if not src.exists():
        raise HTTPException(status_code=404, detail=f"Demo sample not found: {sample_name}")
    token = uuid.uuid4().hex[:12]
    dest = TEMP_DIR / f"{token}_{src.name}"
    shutil.copy2(src, dest)
    UPLOAD_CACHE[token] = {"path": dest, "filename": src.name}
    mod, reason = detect_modality(dest, src.name)
    return _prepare_preview(token, dest, src.name, mod, reason)


@app.post("/api/inspect")
async def inspect_file(
    file: UploadFile = File(...),
    modality_hint: str = Form("auto"),
):
    token, dest = _save_upload(file)
    safe_name = UPLOAD_CACHE[token]["filename"]
    if modality_hint in {"ecg", "cts", "eeg"}:
        mod, reason = modality_hint, f"Manually selected track: {modality_hint.upper()}"
    else:
        mod, reason = detect_modality(dest, safe_name)
    if mod == "unknown":
        raise HTTPException(status_code=400, detail=reason)
    return _prepare_preview(token, dest, safe_name, mod, reason)


def _prepare_preview(token: str, dest: Path, filename: str, mod: str, reason: str) -> Dict[str, Any]:
    try:
        if mod == "ecg":
            if registry.ecg_config is None:
                raise HTTPException(status_code=503, detail=registry.ecg_error or "ECG model not loaded")
            parsed = parse_ecg_file(dest, filename, target_len=int(registry.ecg_config.get("seq_len", 140)))
            UPLOAD_CACHE[token]["modality"] = "ecg"
            return {
                "file_token": token,
                "modality": "ecg",
                "detect_reason": reason,
                "preview": {
                    "filename": filename,
                    "source_type": parsed["source_type"],
                    "beat_count": parsed["beat_count"],
                    "seq_len": parsed["seq_len"],
                    "preview_waveform": parsed["preview_waveform"],
                    "warnings": parsed["warnings"],
                },
            }
        if mod == "cts":
            if registry.cts_config is None:
                raise HTTPException(status_code=503, detail=registry.cts_error or "CTS model not loaded")
            parsed = parse_cts_file(dest, filename, registry.cts_config)
            UPLOAD_CACHE[token]["modality"] = "cts"
            return {
                "file_token": token,
                "modality": "cts",
                "detect_reason": reason,
                "preview": parsed,
            }
        if mod == "eeg":
            if registry.eeg_config is None:
                raise HTTPException(status_code=503, detail=registry.eeg_error or "EEG model not loaded")
            hdr = inspect_eeg_header(dest, filename, registry.eeg_config["brain_channels"])
            UPLOAD_CACHE[token]["modality"] = "eeg"
            return {
                "file_token": token,
                "modality": "eeg",
                "detect_reason": reason,
                "preview": hdr,
            }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    raise HTTPException(status_code=400, detail=f"Unsupported modality: {mod}")


class EcgPredictRequest(BaseModel):
    file_token: str
    sfreq: Optional[float] = None
    threshold: float = DEFAULT_THRESHOLDS["ecg"]


@app.post("/api/predict/ecg")
def predict_ecg(req: EcgPredictRequest):
    if registry.ecg_model is None or registry.ecg_config is None:
        raise HTTPException(status_code=503, detail=registry.ecg_error or "ECG model not loaded")
    entry = UPLOAD_CACHE.get(req.file_token)
    if not entry:
        raise HTTPException(status_code=404, detail="Upload session expired. Please re-upload the file.")
    parsed = parse_ecg_file(
        entry["path"], entry["filename"],
        target_len=int(registry.ecg_config.get("seq_len", 140)),
        sfreq=req.sfreq,
    )
    res = run_ecg_inference(parsed["beats"], registry.ecg_model, registry.ecg_config, threshold=req.threshold)
    res["source_type"] = parsed["source_type"]
    res["warnings"] = parsed["warnings"]
    return res


class CtsPredictRequest(BaseModel):
    values: Dict[str, Any]
    threshold: float = DEFAULT_THRESHOLDS["cts"]


@app.post("/api/predict/cts")
def predict_cts(req: CtsPredictRequest):
    if registry.cts_xgb is None or registry.cts_scaler is None or registry.cts_config is None:
        raise HTTPException(status_code=503, detail=registry.cts_error or "CTS model not loaded")
    return run_cts_inference(
        patient_values=req.values,
        xgb_model=registry.cts_xgb,
        rf_model=registry.cts_rf,
        scaler=registry.cts_scaler,
        config=registry.cts_config,
        threshold=req.threshold,
    )


class EegPredictRequest(BaseModel):
    file_token: str
    channel_mapping: Optional[Dict[str, str]] = None
    start_epoch: int = 0
    max_epochs: int = 20
    focus_pos: int = 0
    csv_sfreq: Optional[float] = None
    threshold: float = DEFAULT_THRESHOLDS["eeg"]


@app.post("/api/predict/eeg")
def predict_eeg(req: EegPredictRequest):
    if registry.eeg_model is None or registry.eeg_scaler is None or registry.eeg_config is None:
        raise HTTPException(status_code=503, detail=registry.eeg_error or "EEG model not loaded")
    entry = UPLOAD_CACHE.get(req.file_token)
    if not entry:
        raise HTTPException(status_code=404, detail="Upload session expired. Please re-upload the file.")
    cfg = registry.eeg_config
    loaded = load_eeg_epochs(
        file_path=entry["path"],
        filename=entry["filename"],
        expected_channels=cfg["brain_channels"],
        channel_mapping=req.channel_mapping,
        l_freq=float(cfg.get("l_freq", 0.5)),
        h_freq=float(cfg.get("h_freq", 30.0)),
        target_sfreq=float(cfg.get("sfreq", 100.0)),
        epoch_sec=float(cfg.get("epoch_duration_sec", 30.0)),
        start_epoch=req.start_epoch,
        max_epochs=min(max(req.max_epochs, 1), 120),
        csv_sfreq=req.csv_sfreq,
    )
    res = run_eeg_inference(
        X_raw_epochs=loaded["X"],
        epoch_indices=loaded["epoch_indices"],
        model=registry.eeg_model,
        scaler=registry.eeg_scaler,
        config=cfg,
        threshold=req.threshold,
        focus_pos=req.focus_pos,
    )
    res["total_epochs_in_file"] = loaded["total_epochs_in_file"]
    res["original_sfreq"] = loaded["original_sfreq"]
    res["warnings"] = loaded["warnings"]
    return res


class PdfRequest(BaseModel):
    result: Dict[str, Any]
    patient_ref: str = "DEMO-PATIENT"


@app.post("/api/report/pdf")
def report_pdf(req: PdfRequest):
    pdf_bytes = generate_pdf_report(req.result, patient_ref=req.patient_ref)
    fname = f"BiomedAI_{req.result.get('modality', 'report').upper()}_{req.patient_ref}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


# Serve built React offline bundle on single port (localhost:8000)
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
