#!/usr/bin/env python3
"""Generate three fictional procurement PDFs with two intentional discrepancies."""

from pathlib import Path
import argparse

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle


FILES = {
    "northstar_supplier_invoice.pdf": (
        "SUPPLIER INVOICE", "INV-7842",
        ["Invoice number: INV-7842", "Purchase order: PO-6521", "Contract: CT-2170",
         "Supplier: Kestrel Process Supply Ltd", "Bill to: Northstar Facilities Group", "Invoice date: 10 November 2026"],
        ["Item code", "Description", "Quantity", "Unit", "Unit price USD", "Line amount USD"],
        [
            ["CP-100", "Compact pressure monitor", "16", "EA", "125.50", "2,008.00"],
            ["DS-240", "Drive shaft seal", "6", "EA", "87.75", "526.50"],
            ["VT-360", "Vent valve assembly", "12", "EA", "42.25", "507.00"],
        ], "Total due: USD 3,041.50",
    ),
    "northstar_purchase_order.pdf": (
        "PURCHASE ORDER", "PO-6521",
        ["Purchase order: PO-6521", "Contract: CT-2170", "Buyer: Northstar Facilities Group",
         "Supplier: Kestrel Process Supply Ltd", "Order date: 04 November 2026"],
        ["Item code", "Description", "Order quantity", "Unit", "Unit price USD", "Line amount USD"],
        [
            ["CP 100", "Compact pressure monitor", "16", "Each", "125.50", "2,008.00"],
            ["DS 240", "Drive shaft seal", "6", "Each", "82.50", "495.00"],
            ["VT 360", "Vent valve assembly", "10", "Each", "42.25", "422.50"],
        ], "Purchase order total: USD 2,925.50",
    ),
    "northstar_supply_contract.pdf": (
        "MASTER SUPPLY AGREEMENT", "CT-2170",
        ["Contract: CT-2170", "Buyer: Northstar Facilities Group", "Supplier: Kestrel Process Supply Ltd",
         "Effective date: 01 November 2026", "Schedule A specifies the agreed unit price and maximum quantity per order."],
        ["Item code", "Description", "Max quantity", "Unit", "Agreed unit price USD"],
        [
            ["cp–100", "Compact pressure monitor", "20", "Pieces", "125.50"],
            ["ds–240", "Drive shaft seal", "12", "Pieces", "82.50"],
            ["vt–360", "Vent valve assembly", "10", "Pieces", "42.25"],
        ], "Prices are denominated in USD. Quantities are measured per piece.",
    ),
}


def create(path, document):
    title, reference, metadata, columns, rows, footer = document
    pdf = canvas.Canvas(str(path), pagesize=letter, invariant=1)
    pdf.setTitle(f"Northstar Facilities — {title} {reference}")
    pdf.setFont("Helvetica-Bold", 12)
    pdf.setFillColor(colors.HexColor("#214a3a"))
    pdf.drawString(47, 742, "NORTHSTAR FACILITIES")
    pdf.setFont("Helvetica", 9)
    pdf.drawRightString(565, 742, "FICTIONAL REVIEW FIXTURE")
    pdf.setFillColor(colors.HexColor("#1a211e"))
    pdf.setFont("Helvetica-Bold", 21)
    pdf.drawString(47, 697, title)
    pdf.setFont("Helvetica", 11)
    for index, line in enumerate(metadata):
        pdf.drawString(47, 660 - index * 21, line)
    header = ParagraphStyle("grid-head", fontName="Helvetica-Bold", fontSize=9, leading=10)
    widths = [73, 162, 75, 55, 85, 68] if len(columns) == 6 else [85, 170, 86, 67, 110]
    table = Table([[Paragraph(col, header) for col in columns], *rows], colWidths=widths, rowHeights=[35, 34, 34, 34])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e7eee9")),
        ("GRID", (0, 0), (-1, -1), .55, colors.HexColor("#7c9388")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("FONTSIZE", (0, 1), (-1, -1), 10),
    ]))
    table.wrapOn(pdf, 520, 200)
    table.drawOn(pdf, 47, 358)
    pdf.setFont("Helvetica-Bold", 11)
    pdf.drawString(47, 326, footer)
    pdf.setFont("Helvetica", 9)
    pdf.drawString(47, 64, "For interview demonstration. No real supplier, invoice, purchase order, or contract.")
    pdf.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path("samples/reconciliation"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, document in FILES.items():
        create(args.output / filename, document)
