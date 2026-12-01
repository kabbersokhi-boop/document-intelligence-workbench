"""Generate fictional, text-layer RFQ fixtures for Papertrail."""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A3, landscape
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Table, TableStyle

OUTPUT = Path(__file__).resolve().parents[1] / "samples" / "rfq"
HEADER = ("Line", "Product description", "SKU", "Quantity", "Unit", "Thread diameter", "Length",
          "Material", "Grade", "Finish", "Standards", "Performance", "Special instructions")


def table_pdf(filename, title, subtitle, headers, rows, widths):
    canvas = Canvas(str(OUTPUT / filename), pagesize=landscape(A3), invariant=1)
    width, height = landscape(A3)
    canvas.setTitle(title)
    canvas.setFont("Helvetica-Bold", 23)
    canvas.drawString(38, height - 55, title)
    canvas.setFont("Helvetica", 11)
    canvas.drawString(38, height - 76, subtitle)
    table = Table([headers, *rows], colWidths=widths, rowHeights=[32] + [38] * len(rows))
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5efe9")),
        ("GRID", (0, 0), (-1, -1), 0.7, colors.HexColor("#607767")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
    ]))
    table.wrapOn(canvas, width - 76, height - 115)
    table.drawOn(canvas, 38, height - 105 - table._height)
    canvas.setFont("Helvetica-Oblique", 10)
    canvas.drawString(38, 30, "Synthetic test fixture | Papertrail")
    canvas.save()


def main():
    widths = [48, 144, 56, 60, 45, 88, 66, 63, 56, 82, 77, 104, 190]
    table_pdf(
        "canco-synthetic-customer-boq.pdf", "Synthetic customer BOQ | Canco catalogue review",
        "Fictional customer requests for evaluation. No order, quote, or transaction is represented.", HEADER, [
            ("A-01", "Sleeve Anchor", "", "120", "pcs", "M8", "60 mm", "", "", "", "", "", "Standard drawing requested"),
            ("A-02", "Chemical Stud", "", "90", "pcs", "M16", "", "", "", "", "", "", "Length to be confirmed"),
            ("A-03", "Chemical Stud", "", "500", "pcs", "M20", "250 mm", "", "8.8", "HDG", "", "", "Concrete application"),
            ("A-04", "Marble Angle", "", "32", "sets", "", "", "", "", "", "", "", "Submit drawing"),
            ("A-05", "Anchor Rods", "R32N", "24", "pcs", "", "", "", "", "", "", "280 kN pull-out", "For project soil conditions"),
            ("A-06", "Canco Nylon Plug", "", "70", "packs", "", "", "", "", "", "", "", "Size to be confirmed"),
        ], widths,
    )
    table_pdf(
        "independent-boq-catalogue.pdf", "Synthetic manufacturing catalogue | Vela Motion Works",
        "Fictional test data. These are reference configurations for regression verification.",
        ("Product description", "SKU", "Length (mm)", "Material", "Grade", "Finish", "Standards"),
        [
            ("Guide roller", "VR-140", "40", "Alloy steel", "8.8", "Ground", "ISO 2768"),
            ("Guide roller", "VR-160", "60", "Alloy steel", "10.9", "Phosphate", "ISO 2768"),
            ("Retaining collar", "VC-085", "25", "Stainless steel", "A4", "Passivated", ""),
            ("Pivot pin", "VP-207", "70", "Carbon steel", "", "Black oxide", ""),
        ], [185, 100, 110, 133, 105, 122, 148],
    )
    table_pdf(
        "independent-multiline-boq.pdf", "Synthetic customer BOQ | Vela Motion regression",
        "Fictional requests with known technical outcomes.", HEADER, [
            ("B-01", "Guide roller", "VR-140", "24", "pcs", "", "40 mm", "Alloy steel", "8.8", "Ground", "ISO 2768", "", "Include inspection record"),
            ("B-02", "Guide roller", "VR-160", "6", "sets", "", "60 mm", "Alloy steel", "10.9", "Phosphate", "ISO 2768", "", "Keep sets together"),
            ("B-03", "Guide roller", "VR-140", "12", "pcs", "", "40 mm", "Alloy steel", "10.9", "Ground", "", "", "Alternate grade requested"),
            ("B-04", "Retaining collar", "VC-085", "15", "pcs", "", "25 mm", "", "A4", "Passivated", "", "800 N radial load", "Supply test reference"),
            ("B-05", "Pivot pin", "VP-207", "2", "kits", "", "", "", "", "", "", "", "Drawing still pending"),
        ], widths,
    )


if __name__ == "__main__":
    main()
