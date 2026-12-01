"""Write a 100-page maintenance log and a noisy field-sheet scan.

The log is a text PDF. Page 40 has a parts table. Page 97 has the bearing fact.
The field sheet is image-only, slightly rotated and noisy, so OCR has to read it.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUT = ROOT / "samples" / "corpus"
FONT = "/usr/share/fonts/TTF/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"
PAGES = 100


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write_log(OUT / "helios_maintenance_log.pdf")
    write_field_sheet(OUT / "helios_field_sheet_scan.pdf")
    print(f"wrote {OUT / 'helios_maintenance_log.pdf'}")
    print(f"wrote {OUT / 'helios_field_sheet_scan.pdf'}")


def write_log(path: Path) -> None:
    styles = getSampleStyleSheet()
    story = [Paragraph("Helios Clinics maintenance log, fiscal 2026", styles["Title"]), Spacer(1, 12)]
    for number in range(1, PAGES + 1):
        story.append(Paragraph(f"Visit {number}", styles["Heading2"]))
        story.append(
            Paragraph(
                f"Site visit {number}. Filter pressure normal. No unscheduled parts were replaced on this visit.",
                styles["BodyText"],
            )
        )
        if number == 40:
            story.append(Spacer(1, 8))
            story.append(Paragraph("Parts used on this visit", styles["Heading3"]))
            story.append(
                Paragraph(
                    "The seal kit SK-12 was fitted twice. Its unit cost is 44.20 USD.",
                    styles["BodyText"],
                )
            )
            story.append(Spacer(1, 8))
            table = Table(
                [
                    ["Part", "Qty", "Unit cost USD"],
                    ["Seal kit SK-12", "2", "44.20"],
                    ["Gasket SK-9", "1", "9.10"],
                    ["Face seal HS-440-C", "1", "4.80"],
                ],
                hAlign="LEFT",
                colWidths=[220, 80, 120],
            )
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4B3A")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#1F4B3A")),
                        ("FONTSIZE", (0, 0), (-1, -1), 11),
                        ("TOPPADDING", (0, 0), (-1, -1), 6),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            story.append(table)
        if number == 97:
            story.append(Spacer(1, 8))
            story.append(
                Paragraph(
                    "Bearing lot BL-7741 was torqued to 18.6 Nm after the sleeve replacement.",
                    styles["BodyText"],
                )
            )
        if number != PAGES:
            story.append(PageBreak())
    path.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(path), pagesize=letter, title="Helios maintenance log").build(story)


def write_field_sheet(path: Path) -> None:
    from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
    from reportlab.pdfgen import canvas

    image = Image.new("RGB", (1700, 2200), (236, 232, 222))
    draw = ImageDraw.Draw(image)
    body = ImageFont.truetype(FONT, 46)
    bold = ImageFont.truetype(FONT_BOLD, 60)
    draw.rectangle((90, 90, 1610, 2050), outline=(20, 20, 20), width=6)
    draw.text((150, 150), "HELIOS FIELD SHEET", fill="black", font=bold)
    lines = [
        "Meter: HX-17",
        "Offset reading: 0.18 mm",
        "Calibration stamp: KX-9918",
        "Sleeve check signed by the duty technician.",
    ]
    y = 320
    for line in lines:
        draw.text((160, y), line, fill=(10, 10, 10), font=body)
        y += 110
    draw.line((160, 780, 1500, 780), fill="black", width=3)
    draw.text((160, 820), "Meter", fill="black", font=bold)
    draw.text((700, 820), "Reading", fill="black", font=bold)
    draw.text((160, 930), "HX-17", fill="black", font=body)
    draw.text((700, 930), "0.18 mm", fill="black", font=body)
    draw.text((160, 1060), "Stamp", fill="black", font=body)
    draw.text((700, 1060), "KX-9918", fill="black", font=body)
    image = image.rotate(1.2, expand=True, fillcolor=(236, 232, 222))
    image = ImageEnhance.Contrast(image).enhance(1.15)
    image = image.filter(ImageFilter.GaussianBlur(radius=0.4))
    random.seed(17)
    pixels = image.load()
    width, height = image.size
    for _ in range(8000):
        x = random.randrange(width)
        y_px = random.randrange(height)
        pixels[x, y_px] = (30, 30, 30) if random.random() < 0.5 else (210, 206, 196)
    image_path = path.with_suffix(".png")
    image.save(image_path, "PNG")
    page = canvas.Canvas(str(path), pagesize=letter)
    page.setTitle("Helios field sheet")
    page.drawImage(str(image_path), 0, 0, width=letter[0], height=letter[1], preserveAspectRatio=True, anchor="c")
    page.save()
    image_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
