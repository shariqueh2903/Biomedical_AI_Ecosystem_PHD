from __future__ import annotations

import io
import time
from xml.sax.saxutils import escape
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _make_chart_png(result: Dict[str, Any]) -> io.BytesIO:
    buf = io.BytesIO()
    mod = result["modality"]

    if mod == "ecg":
        fig, ax = plt.subplots(figsize=(6.8, 2.5))
        wave = np.array(result["waveform_normalized"])
        sal = np.array(result["saliency"])
        xs = np.arange(len(wave))
        ax.plot(xs, wave, color="#1D4ED8", lw=1.6, label="Normalized ECG Beat")
        ax.fill_between(xs, wave.min(), wave, where=(sal >= 0.45), color="#EF4444", alpha=0.25, label="High Attribution")
        ax.set_title(f"ECG Beat #{result['focus_beat_index']} — {result['prediction']} ({result['confidence']*100:.1f}%)", fontsize=10, fontweight="bold")
        ax.set_xlabel("Sample Index (0–139)")
        ax.set_ylabel("Normalized Amp.")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3)

    elif mod == "cts":
        items = result["shap"]["contributions"][:8][::-1]
        labels = [f"{it['feature']} ({it['raw_value']:.2g})" for it in items]
        vals = [it["contribution"] for it in items]
        clrs = ["#DC2626" if v >= 0 else "#0F766E" for v in vals]
        fig, ax = plt.subplots(figsize=(6.8, 2.8))
        ax.barh(labels, vals, color=clrs, edgecolor="#1F2937", lw=0.5)
        ax.axvline(0, color="#111827", lw=0.9)
        ax.set_title(f"CTS TreeSHAP Contributions — {result['severity']} ({result['confidence']*100:.1f}%)", fontsize=10, fontweight="bold")
        ax.set_xlabel("Contribution (log-odds; Red = Pushes Toward Class, Teal = Away)")
        ax.grid(axis="x", alpha=0.3)
        ax.tick_params(axis="y", labelsize=8)

    else:  # eeg
        fe = result["focus_epoch"]
        spec = np.array(fe["spectrogram_db"])
        heat = np.array(fe["heatmap"])
        t_ax = fe["times_sec"]
        f_ax = fe["frequencies_hz"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.5))
        im1 = ax1.pcolormesh(t_ax, f_ax, spec, shading="auto", cmap="jet")
        ax1.set_title(f"STFT Spectrogram (Epoch #{fe['epoch_index']})", fontsize=9, fontweight="bold")
        ax1.set_xlabel("Time (s)")
        ax1.set_ylabel("Freq (Hz)")
        plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

        im2 = ax2.pcolormesh(t_ax, f_ax, heat, shading="auto", cmap="magma")
        ax2.set_title("Integrated Gradients Focus", fontsize=9, fontweight="bold")
        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Freq (Hz)")
        plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    plt.tight_layout(pad=0.6)
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def generate_pdf_report(result: Dict[str, Any], patient_ref: str = "DEMO-PATIENT") -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=0.6 * inch, rightMargin=0.6 * inch,
        topMargin=0.55 * inch, bottomMargin=0.55 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("T", parent=styles["Heading1"], fontSize=16, textColor=colors.HexColor("#0F172A"), spaceAfter=4)
    sub_style = ParagraphStyle("S", parent=styles["Normal"], fontSize=9, textColor=colors.HexColor("#475569"), spaceAfter=10)
    h2_style = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=11, textColor=colors.HexColor("#1E3A8A"), spaceBefore=10, spaceAfter=4)
    body_style = ParagraphStyle("B", parent=styles["Normal"], fontSize=9.2, leading=13, textColor=colors.HexColor("#1F2937"))
    disc_style = ParagraphStyle("D", parent=styles["Normal"], fontSize=8, leading=11, textColor=colors.HexColor("#991B1B"))

    story = [
        Paragraph("Biomedical AI Decision-Support Report", title_style),
        Paragraph(
            f"Offline Clinical Ecosystem (Ph.D. Research Prototype — Kalinga University, 2026)  |  "
            f"Patient Ref: <b>{escape(patient_ref)}</b>  |  Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
            sub_style,
        ),
    ]

    mod_label = {"ecg": "Track 01 — Heart (ECG)", "cts": "Track 02 — Nerve & Muscle (CTS)", "eeg": "Track 03 — Brain & Sleep (EEG)"}
    meta = result.get("model_meta", {})
    summary_rows = [
        ["Modality", mod_label.get(result["modality"], result["modality"].upper())],
        ["Detected Condition", result["prediction"]],
        ["Severity / Status", result.get("severity", "-")],
        ["Model Confidence", f"{result['confidence']*100:.2f}%  (Threshold: {result.get('threshold_used', 0.7)*100:.0f}%)"],
        ["Triage Urgency", result["triage"]["urgency"]],
        ["Model Used", f"{meta.get('model_name', '-')}  |  {meta.get('processing_ms', '-')} ms"],
    ]
    tbl = Table(summary_rows, colWidths=[1.8 * inch, 5.2 * inch])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 10))

    # Class probabilities table
    story.append(Paragraph("Class Probability Breakdown", h2_style))
    prob_rows = [["Class", "Probability"]] + [[k, f"{v*100:.2f}%"] for k, v in result.get("probabilities", {}).items()]
    ptbl = Table(prob_rows, colWidths=[3.5 * inch, 1.8 * inch], hAlign="LEFT")
    ptbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("PADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(ptbl)
    story.append(Spacer(1, 8))

    # Embedded visual XAI chart
    story.append(Paragraph("Signal Evidence & Explainability (XAI)", h2_style))
    chart_buf = _make_chart_png(result)
    story.append(RLImage(chart_buf, width=6.9 * inch, height=2.6 * inch))
    story.append(Spacer(1, 8))

    # Triage Recommendations
    story.append(Paragraph("Clinical Triage Guidance", h2_style))
    for rec in result["triage"]["recommendations"]:
        story.append(Paragraph(f"• {escape(rec)}", body_style))

    story.append(Spacer(1, 14))
    disc_tbl = Table([[Paragraph(f"<b>IMPORTANT:</b> {escape(result['triage']['disclaimer'])}", disc_style)]], colWidths=[7.0 * inch])
    disc_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEF2F2")),
        ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#FCA5A5")),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(disc_tbl)

    doc.build(story)
    return buf.getvalue()
