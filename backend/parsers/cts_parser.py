from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


REGEX_PATTERNS = {
    "Age": [r"\bage\b\s*[:=\-]?\s*(\d{1,3}(?:\.\d+)?)", r"(\d{1,3})\s*(?:y/?o|yrs?|years?)"],
    "BMI": [r"\bbmi\b\s*[:=\-]?\s*(\d{1,2}(?:\.\d+)?)"],
    "Symptom_Duration": [r"(?:symptom\s*duration|duration)\s*[:=\-]?\s*(\d{1,3}(?:\.\d+)?)"],
    "NRS_Pain": [r"(?:nrs\s*pain|pain\s*score|nrs|vas)\s*[:=\-]?\s*(\d{1,2}(?:\.\d+)?)"],
    "CSA_Median_Nerve": [r"(?:csa\s*(?:of\s*)?(?:median\s*nerve)?|cross[-\s]*sectional\s*area)\s*[:=\-]?\s*(\d{1,2}(?:\.\d+)?)"],
    "PB_Flexor_Retinaculum": [r"(?:palmar\s*bowing|pb\s*flexor\s*retinaculum|\bpb\b)\s*[:=\-]?\s*(\d{1,2}(?:\.\d+)?)"],
}


def _extract_text_from_pdf(file_path: Path) -> str:
    text_parts: List[str] = []
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(file_path))
        for page in reader.pages:
            t = page.extract_text() or ""
            if t.strip():
                text_parts.append(t)
    except Exception:
        pass
    return "\n".join(text_parts)


def _extract_text_from_image(file_path: Path) -> tuple[str, List[str]]:
    warnings: List[str] = []
    try:
        import pytesseract
        from PIL import Image
        img = Image.open(file_path)
        text = pytesseract.image_to_string(img)
        return text, warnings
    except ImportError:
        warnings.append(
            "Offline OCR library (pytesseract) is not installed. Please fill the values manually "
            "or install pytesseract + Tesseract OCR."
        )
        return "", warnings
    except Exception as exc:
        warnings.append(f"OCR extraction failed ({exc}). Please verify/enter values manually.")
        return "", warnings


def _regex_extract_fields(text: str, config: Dict[str, Any]) -> Dict[str, Any]:
    extracted: Dict[str, Any] = {}
    lower = text.lower()

    for field, patterns in REGEX_PATTERNS.items():
        for pat in patterns:
            m = re.search(pat, lower, re.I)
            if m:
                extracted[field] = float(m.group(1))
                break

    if re.search(r"\bfemale\b|\bsex\s*[:=]?\s*f\b", lower):
        extracted["Sex"] = 0.0
    elif re.search(r"\bmale\b|\bsex\s*[:=]?\s*m\b", lower):
        extracted["Sex"] = 1.0

    if re.search(r"\bdiabetes\b\s*[:=\-]?\s*(?:yes|true|positive|present|1)", lower):
        extracted["Diabetes"] = 1.0
    elif re.search(r"\bdiabetes\b\s*[:=\-]?\s*(?:no|false|negative|absent|0)", lower):
        extracted["Diabetes"] = 0.0

    if re.search(r"nocturnal\s*pain\s*[:=\-]?\s*(?:yes|true|present|1)", lower):
        extracted["Nocturnal_Pain"] = 1.0
    elif re.search(r"nocturnal\s*pain\s*[:=\-]?\s*(?:no|false|absent|0)", lower):
        extracted["Nocturnal_Pain"] = 0.0

    if re.search(r"thenar\s*weakness\s*[:=\-]?\s*(?:yes|true|present|1)", lower):
        extracted["Thenar_Weakness"] = 1.0
    elif re.search(r"thenar\s*weakness\s*[:=\-]?\s*(?:no|false|absent|0)", lower):
        extracted["Thenar_Weakness"] = 0.0

    if re.search(r"(?:involved\s*side|side|hand)\s*[:=\-]?\s*(?:right|r|1)", lower):
        extracted["Involved_Side"] = 1.0
    elif re.search(r"(?:involved\s*side|side|hand)\s*[:=\-]?\s*(?:left|l|0)", lower):
        extracted["Involved_Side"] = 0.0

    # Fill missing fields with dataset defaults clearly marked by caller
    defaults: Dict[str, Any] = {}
    meta = config.get("feature_meta", {})
    for col in config.get("feature_columns", []):
        if col in extracted:
            defaults[col] = extracted[col]
        elif col in meta:
            m = meta[col]
            defaults[col] = m.get("median") if m.get("type") == "number" else m.get("mode", 0.0)
        else:
            defaults[col] = 0.0

    return {"extracted_raw": extracted, "values": defaults}


def parse_cts_file(file_path: Path, filename: str, config: Dict[str, Any]) -> Dict[str, Any]:
    """Parses CSV/XLSX/PDF/Image CTS reports into editable feature dictionaries for human verification."""
    ext = Path(filename).suffix.lower()
    feature_columns = config.get("feature_columns", [])
    warnings: List[str] = []
    source_type = "tabular"
    rows: List[Dict[str, Any]] = []
    auto_extracted_keys: List[str] = []
    extracted_text_snippet = ""

    if ext in {".csv", ".xlsx", ".xls", ".tsv"}:
        if ext in {".xlsx", ".xls"}:
            df = pd.read_excel(file_path)
        else:
            sep = "\t" if ext == ".tsv" else ","
            df = pd.read_csv(file_path, sep=sep)

        col_lookup = {str(c).strip().lower(): c for c in df.columns}
        missing_cols = [fc for fc in feature_columns if fc.lower() not in col_lookup]
        if missing_cols:
            warnings.append(
                f"Missing columns filled with dataset median/mode defaults: {', '.join(missing_cols)}"
            )

        meta = config.get("feature_meta", {})
        for _, r in df.head(25).iterrows():
            rec: Dict[str, Any] = {}
            for fc in feature_columns:
                orig_col = col_lookup.get(fc.lower())
                if orig_col is not None and pd.notna(r[orig_col]):
                    val = r[orig_col]
                    try:
                        rec[fc] = float(val)
                    except (ValueError, TypeError):
                        rec[fc] = str(val)
                else:
                    m = meta.get(fc, {})
                    rec[fc] = m.get("median") if m.get("type") == "number" else m.get("mode", 0.0)
            if "Expected_Severity" in df.columns and pd.notna(r.get("Expected_Severity")):
                rec["_expected"] = str(r["Expected_Severity"])
            elif "Severity" in df.columns and pd.notna(r.get("Severity")):
                rec["_expected"] = str(r["Severity"])
            rows.append(rec)
        auto_extracted_keys = [fc for fc in feature_columns if fc.lower() in col_lookup]

    elif ext == ".pdf":
        source_type = "pdf_ocr"
        text = _extract_text_from_pdf(file_path)
        if not text.strip():
            warnings.append("No selectable text found in PDF (may be scanned). Please enter/verify fields below.")
        parsed = _regex_extract_fields(text, config)
        rows = [parsed["values"]]
        auto_extracted_keys = list(parsed["extracted_raw"].keys())
        extracted_text_snippet = text[:800]
        warnings.append("PDF extraction is assisted — please verify every value before clicking Run AI Analysis.")

    elif ext in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
        source_type = "image_ocr"
        text, ocr_warns = _extract_text_from_image(file_path)
        warnings.extend(ocr_warns)
        parsed = _regex_extract_fields(text, config)
        rows = [parsed["values"]]
        auto_extracted_keys = list(parsed["extracted_raw"].keys())
        extracted_text_snippet = text[:800]
        warnings.append("Image OCR is assisted — please verify every value before clicking Run AI Analysis.")
    else:
        raise ValueError(f"Unsupported CTS file format: {ext}")

    # Range check warning for PB_Flexor_Retinaculum (0.10-0.50 in trained model)
    if rows:
        pb = rows[0].get("PB_Flexor_Retinaculum")
        if isinstance(pb, (int, float)) and pb > 1.0:
            warnings.append(
                f"Notice: PB_Flexor_Retinaculum={pb} is outside the training range (0.10–0.50). "
                "Verify units before running inference."
            )

    return {
        "modality": "cts",
        "filename": filename,
        "source_type": source_type,
        "row_count": len(rows),
        "rows": rows,
        "auto_extracted_keys": auto_extracted_keys,
        "feature_columns": feature_columns,
        "feature_meta": config.get("feature_meta", {}),
        "extracted_text_snippet": extracted_text_snippet,
        "warnings": warnings,
    }
