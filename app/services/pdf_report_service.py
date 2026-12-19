"""In-memory PDF report generator for CKD, Diabetes, and Pneumonia predictions."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
from typing import Any

from fpdf import FPDF

from app.services import tabular_predictor

MODELS_ROOT = Path(__file__).resolve().parent.parent.parent / "models"

_DISEASE_TITLES = {
    "ckd": "Chronic Kidney Disease (CKD) Prediction Report",
    "diabetes": "Diabetes Risk Prediction Report",
    "pneumonia": "Pneumonia (Chest X-Ray) Prediction Report",
}


class PdfReportError(Exception):
    """Raised when a PDF prediction report cannot be generated."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _safe_text(value: Any) -> str:
    """Convert arbitrary text to Latin-1 safe string for core PDF fonts."""
    text = str(value if value is not None else "")
    return text.encode("latin-1", "replace").decode("latin-1")


def _load_feature_metadata(disease: str) -> list[dict[str, Any]]:
    """Load ordered feature metadata from models/<disease>/feature_schema.json if present."""
    schema_path = MODELS_ROOT / disease / "feature_schema.json"
    if not schema_path.exists():
        return []
    try:
        data = json.loads(schema_path.read_text(encoding="utf-8"))
        return data.get("features", [])
    except Exception:
        return []


def _add_section_heading(pdf: FPDF, title: str) -> None:
    """Render a consistent section heading."""
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(24, 58, 99)
    pdf.cell(0, 7, _safe_text(title), new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(200, 210, 222)
    y = pdf.get_y()
    pdf.line(12, y, 198, y)
    pdf.ln(3)
    pdf.set_text_color(30, 30, 30)


def _draw_probability_chart_and_table(pdf: FPDF, probabilities: dict[str, float]) -> None:
    """Draw a horizontal probability bar chart and a structured probability table."""
    if not probabilities:
        pdf.set_font("Helvetica", "I", 9)
        pdf.cell(0, 6, "No class probabilities recorded.", new_x="LMARGIN", new_y="NEXT")
        return

    # 1. Horizontal Probability Bar Chart
    label_w = 42.0
    bar_max_w = 112.0
    pct_w = 24.0
    row_h = 8.0
    start_x = 14.0

    for idx, (cls_name, prob_val) in enumerate(probabilities.items()):
        prob = max(0.0, min(1.0, float(prob_val)))
        y = pdf.get_y()
        if y > 265:
            pdf.add_page()
            y = pdf.get_y()

        pdf.set_xy(start_x, y)
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(label_w, row_h, _safe_text(cls_name)[:24])

        track_x = start_x + label_w + 2.0
        track_y = y + 1.5
        track_h = 5.0

        # Background track
        pdf.set_fill_color(232, 237, 242)
        pdf.rect(track_x, track_y, bar_max_w, track_h, style="F")

        # Filled bar
        fill_w = bar_max_w * prob
        if fill_w > 0:
            if idx == 0:
                pdf.set_fill_color(37, 99, 235)
            else:
                pdf.set_fill_color(13, 148, 136)
            pdf.rect(track_x, track_y, fill_w, track_h, style="F")

        pdf.set_xy(track_x + bar_max_w + 3.0, y)
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(pct_w, row_h, f"{prob * 100:.2f}%", new_x="LMARGIN", new_y="NEXT")

    pdf.ln(3)

    # 2. Probability Table
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_fill_color(240, 244, 248)
    pdf.cell(95, 7, "Class Label", border=1, fill=True)
    pdf.cell(45, 7, "Probability", border=1, fill=True)
    pdf.cell(46, 7, "Percentage", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 9)
    for cls_name, prob_val in probabilities.items():
        prob = max(0.0, min(1.0, float(prob_val)))
        pdf.cell(95, 6.5, _safe_text(cls_name), border=1)
        pdf.cell(45, 6.5, f"{prob:.4f}", border=1)
        pdf.cell(46, 6.5, f"{prob * 100:.2f}%", border=1, new_x="LMARGIN", new_y="NEXT")


def build_disease_pdf_report(
    disease: str,
    prediction: dict[str, Any],
    original_image_bytes: bytes | None = None,
    gradcam_image_bytes: bytes | None = None,
) -> bytes:
    """Build a self-contained PDF report in memory from an already-computed prediction."""
    if not prediction:
        raise PdfReportError("No prediction data available to export.", status_code=404)

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_margins(left=12, top=12, right=12)
    pdf.add_page()

    # Header banner
    pdf.set_fill_color(24, 58, 99)
    pdf.rect(12, 12, 186, 20, style="F")
    pdf.set_xy(16, 14)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 7, "Medical Data Lab & Disease Prediction", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(16)
    pdf.set_font("Helvetica", "", 10)
    report_title = _DISEASE_TITLES.get(disease, f"{disease.upper()} Prediction Report")
    pdf.cell(0, 6, _safe_text(report_title), new_x="LMARGIN", new_y="NEXT")

    pdf.set_y(35)
    pdf.set_text_color(80, 80, 80)
    pdf.set_font("Helvetica", "", 8.5)
    predicted_at = prediction.get("predicted_at") or "Not recorded (legacy session entry)"
    exported_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    details = prediction.get("details") or {}
    model_name = details.get("model_type") or disease.upper()

    pdf.cell(93, 5, f"Prediction Date/Time: {_safe_text(predicted_at)}")
    pdf.cell(93, 5, f"Report Exported: {exported_at}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 5, f"Model: {_safe_text(model_name)}", new_x="LMARGIN", new_y="NEXT")

    # Prediction Summary
    _add_section_heading(pdf, "Prediction Summary")
    label = _safe_text(prediction.get("label", "Unknown"))
    conf = float(prediction.get("probability", 0.0)) * 100.0
    interpretation = _safe_text(prediction.get("interpretation", ""))

    pdf.set_fill_color(245, 248, 252)
    box_y = pdf.get_y()
    pdf.rect(12, box_y, 186, 16, style="F")
    pdf.set_xy(15, box_y + 2)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(20, 20, 20)
    pdf.cell(95, 6, f"Predicted Result: {label}")
    pdf.cell(85, 6, f"Confidence: {conf:.1f}%", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(15)
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 6, f"Raw Class: {_safe_text(prediction.get('raw_class', '-'))}", new_x="LMARGIN", new_y="NEXT")

    pdf.ln(3)
    if interpretation:
        pdf.set_font("Helvetica", "", 9.5)
        pdf.multi_cell(0, 5, interpretation)

    # Class Probabilities (Chart + Table)
    _add_section_heading(pdf, "Class Probabilities")
    probabilities = prediction.get("probabilities") or {}
    _draw_probability_chart_and_table(pdf, probabilities)

    # Model-specific Input / Imaging Section
    if disease in ("ckd", "diabetes"):
        _add_section_heading(pdf, "Input Data Used for Prediction")
        input_features = prediction.get("input_features")
        if isinstance(input_features, dict) and input_features:
            schema_meta = _load_feature_metadata(disease)
            meta_by_name = {f.get("name"): f for f in schema_meta}
            ordered_keys = [f.get("name") for f in schema_meta if f.get("name") in input_features]
            for k in input_features:
                if k not in ordered_keys:
                    ordered_keys.append(k)

            pdf.set_font("Helvetica", "B", 8.5)
            pdf.set_fill_color(240, 244, 248)
            pdf.cell(78, 6.5, "Clinical Feature", border=1, fill=True)
            pdf.cell(48, 6.5, "Field Key", border=1, fill=True)
            pdf.cell(32, 6.5, "Value", border=1, fill=True)
            pdf.cell(28, 6.5, "Unit", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")

            pdf.set_font("Helvetica", "", 8.5)
            for key in ordered_keys:
                fmeta = meta_by_name.get(key, {})
                human_label = fmeta.get("label") or key
                unit = fmeta.get("unit") or "-"
                val = input_features.get(key, "")
                pdf.cell(78, 6, _safe_text(human_label)[:42], border=1)
                pdf.cell(48, 6, _safe_text(key)[:26], border=1)
                pdf.cell(32, 6, _safe_text(val)[:18], border=1)
                pdf.cell(28, 6, _safe_text(unit)[:15], border=1, new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.set_font("Helvetica", "I", 9)
            pdf.multi_cell(
                0,
                5,
                "Input feature values were not recorded for this prediction (saved prior to PDF input logging).",
            )
    elif disease == "pneumonia":
        _add_section_heading(pdf, "Chest X-Ray Input & Grad-CAM Visualization")
        filename = _safe_text(prediction.get("filename", "upload.png"))
        grad_note = _safe_text(prediction.get("gradcam_note") or "Grad-CAM not generated.")
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(0, 5.5, f"Uploaded Image Filename: {filename}", new_x="LMARGIN", new_y="NEXT")
        pdf.cell(0, 5.5, f"Grad-CAM Status: {grad_note}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

        if pdf.get_y() > 195:
            pdf.add_page()

        img_top_y = pdf.get_y()
        left_x = 14.0
        right_x = 108.0
        box_w = 86.0
        box_h = 72.0

        pdf.set_font("Helvetica", "B", 9)
        pdf.set_xy(left_x, img_top_y)
        pdf.cell(box_w, 5, "Original Uploaded X-Ray")
        pdf.set_xy(right_x, img_top_y)
        pdf.cell(box_w, 5, "Grad-CAM Attention Overlay", new_x="LMARGIN", new_y="NEXT")

        frame_y = img_top_y + 6.0
        pdf.set_draw_color(200, 205, 212)
        pdf.rect(left_x, frame_y, box_w, box_h)
        pdf.rect(right_x, frame_y, box_w, box_h)

        if original_image_bytes:
            pdf.image(BytesIO(original_image_bytes), x=left_x + 2, y=frame_y + 2, w=box_w - 4, h=box_h - 4, keep_aspect_ratio=True)
        else:
            pdf.set_xy(left_x + 4, frame_y + 30)
            pdf.set_font("Helvetica", "I", 8.5)
            pdf.multi_cell(box_w - 8, 5, "Original image not available in session.", align="C")

        if gradcam_image_bytes:
            pdf.image(BytesIO(gradcam_image_bytes), x=right_x + 2, y=frame_y + 2, w=box_w - 4, h=box_h - 4, keep_aspect_ratio=True)
        else:
            pdf.set_xy(right_x + 4, frame_y + 30)
            pdf.set_font("Helvetica", "I", 8.5)
            pdf.multi_cell(box_w - 8, 5, "Grad-CAM image not available.", align="C")

        pdf.set_y(frame_y + box_h + 4)

    # Medical Disclaimer
    _add_section_heading(pdf, "Medical Disclaimer")
    disclaimer = _safe_text(prediction.get("disclaimer") or tabular_predictor.MEDICAL_DISCLAIMER)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(70, 70, 70)
    pdf.multi_cell(0, 4.8, disclaimer)

    return bytes(pdf.output())
