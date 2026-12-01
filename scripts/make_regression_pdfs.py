"""Write the regression PDFs that the revised 100-page log must not replace.

The one-row seal-kit file is the original difficult shape: a visit sentence,
a "Parts used" heading, and a single data row. It does not contain the prose
sentence that was added to the maintenance log.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "samples" / "regression"
FONT = "/usr/share/fonts/TTF/DejaVuSans.ttf"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    _one_row(OUT / "seal_kit_onerow.pdf")
    _one_row_plain(OUT / "seal_kit_plain.pdf")
    _merged(OUT / "merged_cells.pdf")
    _multipage(OUT / "multipage_table.pdf")
    _batched(OUT / "batched_pages.pdf")
    _final_fact(OUT / "final_page_fact.pdf")
    _digital(OUT / "digital_only.pdf")
    _mixed(OUT / "mixed_digital_scan.pdf")
    _alongside(OUT / "digital_plus_scan_region.pdf")
    print(f"wrote regression PDFs in {OUT}")


def _one_row(path: Path) -> None:
    styles = getSampleStyleSheet()
    table = Table(
        [["Part", "Qty", "Unit cost USD"], ["Seal kit SK-12", "2", "44.20"]],
        hAlign="LEFT",
        colWidths=[180, 70, 120],
    )
    table.setStyle(_grid())
    story = [
        Paragraph("Visit 40", styles["Heading2"]),
        Paragraph(
            "Site visit 40. Filter pressure normal. No unscheduled parts were replaced on this visit.",
            styles["BodyText"],
        ),
        Paragraph("Parts used", styles["Heading3"]),
        Spacer(1, 8),
        table,
    ]
    SimpleDocTemplate(str(path), pagesize=letter, title="One-row seal kit").build(story)


def _one_row_plain(path: Path) -> None:
    """Closer to the lost one-row file: default table metrics, no header fill."""

    styles = getSampleStyleSheet()
    table = Table([["Part", "Qty", "Unit cost USD"], ["Seal kit SK-12", "2", "44.20"]], hAlign="LEFT")
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.25, colors.black), ("FONTSIZE", (0, 0), (-1, -1), 9)]))
    story = [
        Paragraph("Visit 40", styles["Heading2"]),
        Paragraph(
            "Site visit 40. Filter pressure normal. No unscheduled parts were replaced on this visit.",
            styles["BodyText"],
        ),
        Paragraph("Parts used", styles["Heading3"]),
        table,
    ]
    SimpleDocTemplate(str(path), pagesize=letter, title="Plain one-row seal kit").build(story)


def _merged(path: Path) -> None:
    styles = getSampleStyleSheet()
    table = Table(
        [
            ["Part", "Quote", "Quote"],
            ["SK-12", "MERGE-SPAN-44", "MERGE-SPAN-44"],
        ],
        hAlign="LEFT",
        colWidths=[120, 160, 160],
    )
    table.setStyle(
        TableStyle(
            [
                *_grid_commands(),
                ("SPAN", (1, 0), (2, 0)),
                ("SPAN", (1, 1), (2, 1)),
            ]
        )
    )
    story = [
        Paragraph("Merged price cell", styles["Heading2"]),
        Paragraph("The merged cell below is one price, MERGE-SPAN-44, spanning two columns.", styles["BodyText"]),
        Spacer(1, 8),
        table,
    ]
    SimpleDocTemplate(str(path), pagesize=letter, title="Merged cells").build(story)


def _multipage(path: Path) -> None:
    styles = getSampleStyleSheet()
    rows = [["Row", "Note"]]
    for number in range(1, 36):
        label = "HEAD-ROW-01" if number == 1 else "TAIL-ROW-77" if number == 35 else f"row {number}"
        rows.append([label, f"maintenance line {number}"])
    table = Table(rows, hAlign="LEFT", colWidths=[160, 280], repeatRows=1)
    table.setStyle(_grid())
    story = [Paragraph("Multi-page parts list", styles["Heading2"]), table]
    SimpleDocTemplate(str(path), pagesize=letter, title="Multi-page table").build(story)


def _batched(path: Path) -> None:
    styles = getSampleStyleSheet()
    story = []
    for number in range(1, 17):
        story.append(Paragraph(f"Batch page {number}", styles["Heading2"]))
        story.append(Paragraph(f"BATCH-PAGE-{number:02d} is the marker for this page.", styles["BodyText"]))
        if number != 16:
            story.append(PageBreak())
    SimpleDocTemplate(str(path), pagesize=letter, title="Batched pages").build(story)


def _final_fact(path: Path) -> None:
    styles = getSampleStyleSheet()
    story = []
    for number in range(1, 4):
        story.append(Paragraph(f"Inspection page {number}", styles["Heading2"]))
        if number == 4:
            break
        story.append(Paragraph("Earlier pages do not state the closure code.", styles["BodyText"]))
        story.append(PageBreak())
    story.append(Paragraph("Closure code ZZ-1009 confirms the final inspection.", styles["BodyText"]))
    SimpleDocTemplate(str(path), pagesize=letter, title="Final page fact").build(story)


def _digital(path: Path) -> None:
    page = canvas.Canvas(str(path), pagesize=letter)
    page.setFont("Times-Roman", 12)
    page.drawString(72, 720, "Digital needle DIGI-100 is on the text layer of this one-page PDF.")
    page.save()


def _mixed(path: Path) -> None:
    page = canvas.Canvas(str(path), pagesize=letter)
    page.setFont("Times-Roman", 12)
    page.drawString(72, 720, "Page one is digital and states DIGI-PAGE-1 with no scanned region.")
    page.showPage()
    image = _render("SCAN-PAGE-2 is only in the image.")
    png = path.with_suffix(".page2.png")
    image.save(png)
    page.drawImage(str(png), 36, 360, width=540, height=360)
    page.save()
    png.unlink(missing_ok=True)


def _alongside(path: Path) -> None:
    image = _render("Image needle MIX-IMG-77")
    png = path.with_suffix(".region.png")
    image.save(png)
    page = canvas.Canvas(str(path), pagesize=letter)
    page.setFont("Times-Roman", 12)
    page.drawString(
        72,
        740,
        "This page has a digital sentence that is long enough to look like a real text layer for the parser.",
    )
    # Large enough to exceed the 8 percent image rule, so OCR is not skipped.
    page.drawImage(str(png), 72, 280, width=468, height=360)
    page.save()
    png.unlink(missing_ok=True)


def _render(text: str) -> Image.Image:
    image = Image.new("RGB", (1400, 500), "white")
    draw = ImageDraw.Draw(image)
    draw.text((40, 180), text, fill="black", font=ImageFont.truetype(FONT, 54))
    return image


def _grid():
    return TableStyle(_grid_commands())


def _grid_commands():
    return [
        ("GRID", (0, 0), (-1, -1), 0.4, colors.black),
        ("FONTSIZE", (0, 0), (-1, -1), 11),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4B3A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ]


if __name__ == "__main__":
    sys.exit(main())
