"""Write the Helios library into samples/corpus/.

Text and tables come from diw.corpus. The invoice is image-only so OCR has to
read it. The Docling technical report is downloaded separately and is not
regenerated here.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from diw.corpus import (
    INVOICE_TEXT,
    PARTS_CAL,
    PARTS_COLUMNS,
    PARTS_ENV,
    PARTS_ROWS,
    PARTS_TITLE,
    REPORT_COLUMNS,
    REPORT_FINDING,
    REPORT_NOTE,
    REPORT_ROWS,
    REPORT_TITLE,
    RUNBOOK_COLUMNS,
    RUNBOOK_ESCALATION,
    RUNBOOK_MAINTENANCE,
    RUNBOOK_ROWS,
    RUNBOOK_TITLE,
)

OUT = ROOT / "samples" / "corpus"
FONT = "/usr/share/fonts/TTF/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write_spec(OUT / "helios_parts_spec.pdf")
    write_runbook(OUT / "helios_ops_runbook.pdf")
    write_report(OUT / "helios_q3_report.pdf")
    write_invoice(OUT / "helios_invoice_scan.pdf")
    print(f"wrote {OUT}")


def write_spec(path: Path) -> None:
    styles = getSampleStyleSheet()
    story = [
        Paragraph(PARTS_TITLE, styles["Title"]),
        Spacer(1, 12),
        Paragraph("1. Approved parts", styles["Heading2"]),
        Paragraph(
            "This specification lists the approved parts for the Helios intake sensor HS-440. "
            "Critical parts fail the assembly if the measured value is outside tolerance.",
            styles["BodyText"],
        ),
        Spacer(1, 8),
        _grid(PARTS_COLUMNS, PARTS_ROWS),
        Spacer(1, 12),
        Paragraph("2. Operating limits", styles["Heading2"]),
        Paragraph(PARTS_ENV, styles["BodyText"]),
        Spacer(1, 8),
        Paragraph("3. Calibration", styles["Heading2"]),
        Paragraph(PARTS_CAL, styles["BodyText"]),
        PageBreak(),
        Paragraph("4. Incoming inspection", styles["Heading2"]),
        Paragraph(
            "Reject a sensor head when the bore is outside plus or minus 0.05 mm of nominal. "
            "The cable harness may vary by 2 mm. Record the vendor lot on the inspection sheet.",
            styles["BodyText"],
        ),
    ]
    _build(path, PARTS_TITLE, story)


def write_runbook(path: Path) -> None:
    styles = getSampleStyleSheet()
    story = [
        Paragraph(RUNBOOK_TITLE, styles["Title"]),
        Spacer(1, 12),
        Paragraph("1. Queues", styles["Heading2"]),
        Paragraph(
            "Clinic operations uses the targets below. First response is the first human reply. "
            "The resolution target is when the ticket must be closed.",
            styles["BodyText"],
        ),
        Spacer(1, 8),
        _grid(RUNBOOK_COLUMNS, RUNBOOK_ROWS),
        Spacer(1, 12),
        Paragraph("2. Escalation", styles["Heading2"]),
        Paragraph(RUNBOOK_ESCALATION, styles["BodyText"]),
        Spacer(1, 8),
        Paragraph("3. Maintenance", styles["Heading2"]),
        Paragraph(RUNBOOK_MAINTENANCE, styles["BodyText"]),
    ]
    _build(path, RUNBOOK_TITLE, story)


def write_report(path: Path) -> None:
    styles = getSampleStyleSheet()
    story = [
        Paragraph(REPORT_TITLE, styles["Title"]),
        Spacer(1, 12),
        Paragraph("1. Site metrics", styles["Heading2"]),
        Paragraph(
            "Appointments are completed visits. The no-show rate is missed visits divided by booked visits.",
            styles["BodyText"],
        ),
        Spacer(1, 8),
        _grid(REPORT_COLUMNS, REPORT_ROWS),
        Spacer(1, 12),
        Paragraph("2. Findings", styles["Heading2"]),
        Paragraph(REPORT_FINDING, styles["BodyText"]),
        Spacer(1, 8),
        Paragraph(REPORT_NOTE, styles["BodyText"]),
    ]
    _build(path, REPORT_TITLE, story)


def write_invoice(path: Path) -> None:
    """Rasterize the invoice, then embed only the image. Selectable text would skip OCR."""

    from PIL import Image, ImageDraw, ImageFont
    from reportlab.pdfgen import canvas

    image_path = path.with_suffix(".png")
    image = Image.new("RGB", (1700, 2200), "white")
    draw = ImageDraw.Draw(image)
    body = ImageFont.truetype(FONT, 42)
    bold = ImageFont.truetype(FONT_BOLD, 58)
    draw.rectangle((80, 80, 1620, 2120), outline="black", width=4)
    draw.text((140, 130), "INVOICE", fill="black", font=bold)
    y = 250
    for line in INVOICE_TEXT.splitlines():
        draw.text((140, y), line, fill="black", font=body)
        y += 72
        if line.startswith("Description"):
            draw.line((140, y - 12, 1500, y - 12), fill="black", width=3)
    image.save(image_path, "PNG")
    page = canvas.Canvas(str(path), pagesize=letter)
    page.setTitle("Invoice INV-2026-1844")
    page.drawImage(str(image_path), 0, 0, width=letter[0], height=letter[1], preserveAspectRatio=True, anchor="c")
    page.save()
    image_path.unlink(missing_ok=True)


def _grid(columns: list[str], rows: list[list[str]]) -> Table:
    table = Table([columns, *rows], hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4B3A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#1F4B3A")),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F4F7F5")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def _build(path: Path, title: str, story: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(path), pagesize=letter, title=title).build(story)


if __name__ == "__main__":
    main()
