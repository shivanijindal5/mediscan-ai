import io
import os
from datetime import datetime, timezone
from typing import Optional
from xml.sax.saxutils import escape

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from backend.models import Scan, User, UserRole
from backend.storage import resolve_scan_file

MAX_IMAGE_PX = 1000
JPEG_QUALITY = 85

_FONT_REGULAR = "Helvetica"
_FONT_BOLD = "Helvetica-Bold"
_UNICODE_FONT_READY = False


def _register_unicode_fonts() -> None:
    global _FONT_REGULAR, _FONT_BOLD, _UNICODE_FONT_READY
    if _UNICODE_FONT_READY:
        return

    candidates = [
        # Windows
        (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\arialbd.ttf"),
        (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\segoeuib.ttf"),
        # Linux (Docker python:3.11-slim / DejaVu)
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ]
    for reg_path, bold_path in candidates:
        if os.path.isfile(reg_path):
            try:
                pdfmetrics.registerFont(TTFont("MediScanUnicode", reg_path))
                if os.path.isfile(bold_path):
                    pdfmetrics.registerFont(TTFont("MediScanUnicode-Bold", bold_path))
                    _FONT_BOLD = "MediScanUnicode-Bold"
                else:
                    _FONT_BOLD = "MediScanUnicode"
                _FONT_REGULAR = "MediScanUnicode"
                _UNICODE_FONT_READY = True
                return
            except Exception:
                continue


def _safe_text(text: Optional[str]) -> str:
    raw = "" if text is None else str(text)
    if not _UNICODE_FONT_READY:
        raw = raw.encode("latin-1", "replace").decode("latin-1")
    return escape(raw)


def _load_resized_jpeg_bytes(path_str: Optional[str]) -> Optional[io.BytesIO]:
    if not path_str:
        return None
    try:
        abs_path = resolve_scan_file(path_str)
        if not os.path.isfile(abs_path):
            return None
        with Image.open(abs_path) as img:
            rgb = img.convert("RGB")
            rgb.thumbnail((MAX_IMAGE_PX, MAX_IMAGE_PX), Image.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
            buf.seek(0)
            return buf
    except Exception:
        return None


class _NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_footer(num_pages)
            super().showPage()
        super().save()

    def _draw_footer(self, page_count: int):
        self.saveState()
        self.setFont(_FONT_REGULAR, 8)
        self.setFillColor(colors.HexColor("#64748b"))
        self.drawString(16 * mm, 10 * mm, "MediScan AI Research Decision-Support Prototype — Not for Medical Diagnosis")
        self.drawRightString(A4[0] - 16 * mm, 10 * mm, f"Page {self._pageNumber} of {page_count}")
        self.restoreState()


def build_scan_report(scan: Scan, user: User) -> bytes:
    """Build an A4 PDF report in memory for a saved Scan and its owner."""
    _register_unicode_fonts()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=15 * mm,
        bottomMargin=18 * mm,
        title=f"MediScan AI Report #{scan.id}",
    )

    styles = getSampleStyleSheet()
    style_title = ParagraphStyle(
        "MSTitle", parent=styles["Normal"], fontName=_FONT_BOLD, fontSize=15, leading=19, textColor=colors.HexColor("#0f172a")
    )
    style_sub = ParagraphStyle(
        "MSSub", parent=styles["Normal"], fontName=_FONT_REGULAR, fontSize=8.5, leading=12, textColor=colors.HexColor("#475569")
    )
    style_h2 = ParagraphStyle(
        "MSH2", parent=styles["Normal"], fontName=_FONT_BOLD, fontSize=10.5, leading=14, textColor=colors.HexColor("#0e7490"), spaceBefore=6, spaceAfter=3
    )
    style_body = ParagraphStyle(
        "MSBody", parent=styles["Normal"], fontName=_FONT_REGULAR, fontSize=9, leading=12.5, textColor=colors.HexColor("#1e293b")
    )
    style_small = ParagraphStyle(
        "MSSmall", parent=styles["Normal"], fontName=_FONT_REGULAR, fontSize=8, leading=11, textColor=colors.HexColor("#334155")
    )
    style_warn = ParagraphStyle(
        "MSWarn", parent=styles["Normal"], fontName=_FONT_BOLD, fontSize=9, leading=12, textColor=colors.HexColor("#92400e")
    )
    style_disc = ParagraphStyle(
        "MSDisc", parent=styles["Normal"], fontName=_FONT_BOLD, fontSize=8.5, leading=12, textColor=colors.HexColor("#991b1b")
    )

    story = []
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    scan_dt = scan.created_at.strftime("%Y-%m-%d %H:%M UTC") if scan.created_at else "Unknown"
    user_role = user.role.value if isinstance(user.role, UserRole) else str(user.role)

    # 1. Header
    story.append(Paragraph("MediScan AI - Chest Radiograph Analysis Report", style_title))
    story.append(Paragraph(f"Scan ID: #{scan.id} &nbsp;|&nbsp; Generated: {now_utc}", style_sub))
    story.append(Spacer(1, 5 * mm))

    # 2. User / Scan Metadata Block
    meta_data = [
        [
            Paragraph(f"<b>Account Name:</b> {_safe_text(user.full_name)}", style_small),
            Paragraph(f"<b>Email:</b> {_safe_text(user.email)}", style_small),
        ],
        [
            Paragraph(f"<b>Role:</b> {_safe_text(user_role.title())}", style_small),
            Paragraph(f"<b>Scan Date:</b> {_safe_text(scan_dt)}", style_small),
        ],
        [
            Paragraph(f"<b>Filename:</b> {_safe_text(scan.original_filename or 'scan.png')}", style_small),
            Paragraph(f"<b>Report Reference:</b> MS-{scan.id}", style_small),
        ],
    ]
    meta_table = Table(meta_data, colWidths=[89 * mm, 89 * mm])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#cbd5e1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#e2e8f0")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 5 * mm))

    # 3. Images Side by Side
    story.append(Paragraph("Radiograph &amp; Attention Heatmap", style_h2))
    orig_buf = _load_resized_jpeg_bytes(scan.image_path)
    gc_buf = _load_resized_jpeg_bytes(scan.gradcam_path)

    orig_cell = (
        RLImage(orig_buf, width=76 * mm, height=76 * mm, kind="proportional")
        if orig_buf
        else Paragraph("Original radiograph unavailable", style_small)
    )
    gc_cell = (
        RLImage(gc_buf, width=76 * mm, height=76 * mm, kind="proportional")
        if gc_buf
        else Paragraph("Heatmap not available", style_small)
    )
    img_table = Table(
        [
            [Paragraph("<b>Original Radiograph</b>", style_small), Paragraph("<b>Grad-CAM Heatmap</b>", style_small)],
            [orig_cell, gc_cell],
        ],
        colWidths=[89 * mm, 89 * mm],
    )
    img_table.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#cbd5e1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e2e8f0")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(img_table)
    story.append(Spacer(1, 5 * mm))

    # 4. Findings Summary
    story.append(Paragraph("Findings Summary", style_h2))
    top_findings = scan.top_findings or []
    if top_findings:
        summary_items = ", ".join(
            f"{_safe_text(f.get('label', ''))} ({f.get('percentage', 0)}%)" for f in top_findings
        )
        story.append(Paragraph(f"<b>Findings above threshold:</b> {summary_items}", style_body))
    else:
        story.append(Paragraph("<b>No finding above threshold.</b>", style_body))

    if scan.is_low_confidence:
        warn_tbl = Table(
            [[Paragraph("LOW CONFIDENCE WARNING: All pathology scores are weak; no strong finding was detected.", style_warn)]],
            colWidths=[178 * mm],
        )
        warn_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fef3c7")),
            ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#f59e0b")),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(Spacer(1, 2 * mm))
        story.append(warn_tbl)

    story.append(Spacer(1, 4 * mm))

    # 5. Full Predictions Table
    story.append(Paragraph("Full Pathology Probabilities (Sorted Descending)", style_h2))
    preds = sorted(scan.predictions or [], key=lambda p: float(p.get("confidence", 0.0)), reverse=True)
    if preds:
        rows = [[
            Paragraph("<b>Pathology</b>", style_small),
            Paragraph("<b>Probability</b>", style_small),
            Paragraph("<b>Cutoff</b>", style_small),
            Paragraph("<b>Status</b>", style_small),
            Paragraph("<b>Relative Bar</b>", style_small),
        ]]
        table_styles = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
            ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#cbd5e1")),
            ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#e2e8f0")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]
        for r_idx, p in enumerate(preds, start=1):
            pct = float(p.get("percentage", round(float(p.get("confidence", 0.0)) * 100, 1)))
            thresh = p.get("threshold_used")
            thresh_str = f"{round(float(thresh) * 100)}%" if thresh is not None else "N/A"
            detected = bool(p.get("is_detected"))
            bar_blocks = max(1, int(round(pct / 10.0))) if pct > 0 else 0
            bar_str = ("#" * bar_blocks).ljust(10, ".")
            rows.append([
                Paragraph(_safe_text(p.get("label", p.get("raw_label", "Unknown"))), style_small),
                Paragraph(f"{pct:.1f}%", style_small),
                Paragraph(thresh_str, style_small),
                Paragraph("<b>Detected</b>" if detected else "Below cutoff", style_small),
                Paragraph(f"<font face='Courier' size='7'>{bar_str}</font>", style_small),
            ])
            if detected:
                table_styles.append(("BACKGROUND", (0, r_idx), (-1, r_idx), colors.HexColor("#ecfeff")))
            elif r_idx % 2 == 0:
                table_styles.append(("BACKGROUND", (0, r_idx), (-1, r_idx), colors.HexColor("#f8fafc")))

        pred_table = Table(rows, colWidths=[56 * mm, 26 * mm, 22 * mm, 34 * mm, 40 * mm], repeatRows=1)
        pred_table.setStyle(TableStyle(table_styles))
        story.append(pred_table)
    else:
        story.append(Paragraph("No prediction vector stored for this scan.", style_small))

    story.append(Spacer(1, 4 * mm))

    # 6. Input Quality Section
    story.append(Paragraph("Input Quality &amp; OOD Screening", style_h2))
    iq = scan.input_quality or {}
    if iq:
        iq_status = iq.get("status", "unknown")
        metrics = iq.get("metrics") or {}
        dim_str = f"{metrics.get('width', '?')}x{metrics.get('height', '?')} px"
        ae_mse = metrics.get("ae_mse")
        ae_str = f"{ae_mse}" if ae_mse is not None else "N/A"
        story.append(Paragraph(
            f"<b>Status:</b> {_safe_text(str(iq_status).upper())} &nbsp;|&nbsp; "
            f"<b>Resolution:</b> {_safe_text(dim_str)} &nbsp;|&nbsp; "
            f"<b>Autoencoder MSE:</b> {_safe_text(ae_str)}",
            style_small,
        ))
        for w in (iq.get("warnings") or []):
            story.append(Paragraph(f"- {_safe_text(w)}", style_small))
    else:
        story.append(Paragraph("Input quality metadata not recorded for this scan.", style_small))

    story.append(Spacer(1, 4 * mm))

    # 7. Model Information & Limitations
    story.append(Paragraph("Model Information &amp; Limitations", style_h2))
    model_ver = scan.model_version or "Pretrained TorchXRayVision DenseNet-121 + ResNet-50 ensemble"
    story.append(Paragraph(f"<b>Active Models:</b> {_safe_text(model_ver)}", style_small))
    story.append(Paragraph(
        "<b>Limitations:</b> Uses pretrained TorchXRayVision weights (DenseNet-121 trained on NIH ChestX-ray14; "
        "ResNet-50 trained on multi-center CXR datasets). Not validated on external hospital cohorts, cannot detect "
        "conditions outside the 14 target thoracic classes, cannot reliably reject other-body-part X-rays or CT slices, "
        "and may produce false positives or false negatives.",
        style_small,
    ))

    # 8. User Notes
    if scan.notes and scan.notes.strip():
        story.append(Spacer(1, 4 * mm))
        story.append(Paragraph("User Notes", style_h2))
        formatted_notes = _safe_text(scan.notes.strip()).replace("\n", "<br/>")
        story.append(Paragraph(formatted_notes, style_body))

    # 9. Prominent Disclaimer Box
    story.append(Spacer(1, 6 * mm))
    disc_tbl = Table(
        [[Paragraph(
            "DISCLAIMER: This report is generated by an AI decision-support demo. "
            "It is not a medical device and not a diagnosis. "
            "It must be reviewed by a qualified radiologist or physician.",
            style_disc,
        )]],
        colWidths=[178 * mm],
    )
    disc_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fef2f2")),
        ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#dc2626")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(disc_tbl)

    doc.build(story, canvasmaker=_NumberedCanvas)
    return buf.getvalue()
