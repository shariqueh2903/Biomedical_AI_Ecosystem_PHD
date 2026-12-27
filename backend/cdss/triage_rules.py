from __future__ import annotations

from typing import Any, Dict, List

DISCLAIMER = (
    "Decision-Support System Notice — This AI-assisted analysis is intended for screening "
    "and research evaluation only; final diagnosis and treatment require a qualified physician."
)


def build_ecg_triage(
    overall_cls: int, confidence: float, abnormal_count: int, total_beats: int, threshold: float
) -> Dict[str, Any]:
    low_conf = confidence < threshold
    if overall_cls == 0:
        status = "Normal Pattern"
        urgency = "Routine"
        recs = [
            "Uploaded heartbeat waveform(s) align with the trained Normal beat morphology.",
            "Continue routine follow-up if the patient experiences palpitations, dizziness, or chest discomfort.",
        ]
    else:
        status = "Abnormal Beat Pattern Flagged"
        urgency = "Prompt Cardiology Review" if abnormal_count > 1 or confidence >= 0.85 else "Clinician Review"
        recs = [
            f"{abnormal_count} of {total_beats} analyzed beat(s) flagged as abnormal morphology.",
            "Correlate with a full 12-lead ECG and Holter monitoring for specific arrhythmia subtyping (PVC/PAC/AFib).",
            "Note: This exported model screens binary Normal vs. Abnormal morphology on 140-point beats.",
        ]
    if low_conf:
        recs.insert(0, f"Confidence ({confidence*100:.1f}%) is below threshold ({threshold*100:.0f}%) — manual cardiologist inspection strongly recommended.")
    return {"status": status, "urgency": urgency, "recommendations": recs, "disclaimer": DISCLAIMER}


def build_cts_triage(
    severity_label: str, confidence: float, patient_values: Dict[str, float], threshold: float
) -> Dict[str, Any]:
    low_conf = confidence < threshold
    csa = patient_values.get("CSA_Median_Nerve", 0.0)
    pain = patient_values.get("NRS_Pain", 0.0)

    if severity_label == "Mild":
        urgency = "Conservative Care"
        recs = [
            "Consistent with Mild Carpal Tunnel Syndrome grading.",
            "Typical clinical options include nocturnal neutral wrist splinting, ergonomics, and symptom monitoring.",
            "Re-evaluate with repeat NCS/ultrasound if numbness or nocturnal pain worsens.",
        ]
    elif severity_label == "Moderate":
        urgency = "Specialist Follow-Up"
        recs = [
            "Consistent with Moderate CTS grading — consider orthopedic/neurology specialist review.",
            "Correlate ultrasound median nerve CSA with nerve conduction studies (DML, SCV, SNAP).",
            "Discuss non-surgical management (splinting, targeted steroid injection) vs. progression monitoring.",
        ]
    else:
        urgency = "Urgent Orthopedic / Nerve Review"
        recs = [
            "Consistent with Severe CTS grading — prioritize specialist nerve-conduction and surgical consultation.",
            "Assess for thenar muscle atrophy or persistent sensory loss to prevent irreversible axonal loss.",
        ]
    if csa >= 12.0:
        recs.append(f"Enlarged ultrasound median nerve CSA ({csa:.2f} mm²) noted above common clinical cutoff (>12 mm²).")
    if pain >= 7.0:
        recs.append(f"Elevated NRS pain score ({pain:.1f}/10) warrants symptomatic pain-management assessment.")
    if low_conf:
        recs.insert(0, f"Confidence ({confidence*100:.1f}%) is below threshold ({threshold*100:.0f}%) — double-check input measurements and review clinically.")
    return {"status": f"{severity_label} CTS Triage", "urgency": urgency, "recommendations": recs, "disclaimer": DISCLAIMER}


def build_eeg_triage(
    predicted_class: int,
    confidence: float,
    class_counts: Dict[str, int],
    total_epochs: int,
    threshold: float,
) -> Dict[str, Any]:
    low_conf = confidence < threshold
    if predicted_class == 0:
        status = "Normal Healthy Sleep Pattern"
        urgency = "Routine"
        recs = [
            "Analyzed 30-second EEG epoch(s) align with healthy baseline sleep signatures.",
            "Maintain consistent sleep schedule and sleep hygiene.",
        ]
    elif predicted_class == 1:
        status = "Insomnia-Like Hyperarousal Pattern"
        urgency = "Sleep Clinic Review"
        recs = [
            "Elevated fast-frequency arousal signatures consistent with Insomnia patterns.",
            "Consider CBT-I evaluation, caffeine cutoff after 2 PM, and reduced screen exposure before bed.",
            "Correlate with clinical sleep diary and full multi-night history.",
        ]
    elif predicted_class == 2:
        status = "Narcolepsy Pattern Flagged"
        urgency = "Neurology / Sleep Specialist Review"
        recs = [
            "EEG spectrogram matches Narcolepsy-labeled training signatures.",
            "Refer for formal overnight PSG + Multiple Sleep Latency Test (MSLT) confirmation.",
            "Advise caution with driving or heavy machinery until clinically evaluated.",
        ]
    else:
        status = "Sleep Apnea (SDB) Pattern Flagged"
        urgency = "Sleep Study (PSG) Confirmation"
        recs = [
            "EEG spectral pattern matches Sleep Apnea / sleep-disordered breathing signatures.",
            "Confirm with full PSG including SpO2, airflow, and respiratory effort belts; evaluate for CPAP therapy.",
            "General measures: lateral sleeping posture, avoid alcohol/sedatives near bedtime.",
        ]

    if total_epochs > 1:
        summary = ", ".join(f"{k}: {v}/{total_epochs}" for k, v in class_counts.items() if v > 0)
        recs.append(f"Epoch breakdown across {total_epochs} analyzed 30s clips -> {summary}.")
    if low_conf:
        recs.insert(0, f"Confidence ({confidence*100:.1f}%) is below confidence threshold ({threshold*100:.0f}%) — manual sleep-specialist scoring recommended.")

    return {"status": status, "urgency": urgency, "recommendations": recs, "disclaimer": DISCLAIMER}
