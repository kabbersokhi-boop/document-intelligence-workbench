"""Write the sample agreement and an image-only scan into samples/.

The agreement text comes from diw.demo_corpus, which the retrieval tests use too.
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

from diw.demo_corpus import (
    FEE_CAPTION,
    FEE_COLUMNS,
    FEE_ROWS,
    PARTIES,
    PARTIES_HEADING,
    PAYMENT,
    PAYMENT_HEADING,
    SCANNED_NOTICE,
    TERM,
    TERM_HEADING,
    TERMINATION,
    TERMINATION_HEADING,
    TITLE,
    FEES_HEADING,
)


def write_agreement(path: Path) -> None:
    styles = getSampleStyleSheet()
    story = [
        Paragraph(TITLE, styles["Title"]),
        Spacer(1, 16),
        Paragraph(PARTIES_HEADING, styles["Heading2"]),
        Paragraph(PARTIES, styles["BodyText"]),
        Spacer(1, 10),
        Paragraph(TERM_HEADING, styles["Heading2"]),
        Paragraph(TERM, styles["BodyText"]),
        PageBreak(),
        Paragraph(FEES_HEADING, styles["Heading2"]),
        Paragraph(FEE_CAPTION, styles["BodyText"]),
        Spacer(1, 8),
        _fee_table(),
        Spacer(1, 14),
        Paragraph(PAYMENT_HEADING, styles["Heading2"]),
        Paragraph(PAYMENT, styles["BodyText"]),
        PageBreak(),
        Paragraph(TERMINATION_HEADING, styles["Heading2"]),
        Paragraph(TERMINATION, styles["BodyText"]),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(path), pagesize=letter, title=TITLE).build(story)


def write_scanned_notice(path: Path) -> None:
    """A one-page PDF whose only content is a rasterized paragraph, so OCR has to run."""

    import textwrap

    from PIL import Image, ImageDraw, ImageFont
    from reportlab.pdfgen import canvas

    image_path = path.with_suffix(".png")
    image = Image.new("RGB", (1700, 2200), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.load_default(size=36)
    except TypeError:
        font = ImageFont.load_default()
    y = 240
    for line in textwrap.wrap(SCANNED_NOTICE, width=42):
        draw.text((140, y), line, fill="black", font=font)
        y += 64
    image.save(image_path)
    pdf = canvas.Canvas(str(path), pagesize=letter)
    pdf.drawImage(str(image_path), 0, 0, width=letter[0], height=letter[1], preserveAspectRatio=True, anchor="c")
    pdf.save()
    image_path.unlink(missing_ok=True)


def _fee_table() -> Table:
    table = Table([FEE_COLUMNS, *FEE_ROWS], colWidths=[220, 120, 140])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4B3A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
                ("FONTSIZE", (0, 0), (-1, -1), 11),
                ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#1F4B3A")),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F4F7F5")),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def main() -> None:
    samples = ROOT / "samples"
    write_agreement(samples / "services_agreement.pdf")
    write_scanned_notice(samples / "scanned_notice.pdf")
    print(f"wrote {samples / 'services_agreement.pdf'}")
    print(f"wrote {samples / 'scanned_notice.pdf'}")


if __name__ == "__main__":
    main()
