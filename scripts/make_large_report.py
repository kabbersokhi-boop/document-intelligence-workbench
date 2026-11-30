#!/usr/bin/env python3
"""Build a 318-page fictional utility report for the long-PDF acceptance test."""

from __future__ import annotations

import argparse
from pathlib import Path
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import Table, TableStyle


CHAPTERS = (
    ("Operating Overview", ("connections", "service interruption", "metering backlog", "reservoir usage")),
    ("Revenue and Collections", ("monthly receipts", "tariff mix", "unbilled accounts", "cash recovery")),
    ("Water Production", ("treatment throughput", "pump efficiency", "flow monitoring", "plant downtime")),
    ("Distribution Assets", ("pipe renewal", "district isolation", "pressure controls", "inspection work")),
    ("Procurement Controls", ("supplier reviews", "bid exceptions", "purchase orders", "freight invoices")),
    ("Credit and Receivables", ("aging balances", "payment plans", "collection policy", "write-offs")),
    ("Capital Program", ("construction milestones", "change orders", "equipment delivery", "labor accruals")),
    ("Public Service Obligations", ("service credits", "customer refunds", "quality checks", "billing disputes")),
    ("Financial Risk", ("interest sensitivity", "counterparty exposure", "loss reserves", "insurance coverage")),
    ("Audit and Compliance", ("control testing", "access reviews", "audit sampling", "case closure")),
    ("Treasury and Liquidity", ("cash equivalents", "deposit maturities", "reserve accounts", "hedge settlements")),
    ("Appendices and Sign-off", ("closing schedules", "ledger tie-outs", "approval routing", "governance record")),
)

TABLES = {
    38: ("Collections control register", "CR-3883", "Receipts held for verification", "USD 1,243,980", "17 Sep 2025"),
    134: ("Receivables aging schedule", "AR-6417", "Industrial receivables allowance", "USD 8,617,240", "28 Nov 2025"),
    208: ("Dispute settlement schedule", "DS-8208", "Pending service-credit accrual", "USD 912,500", "04 Dec 2025"),
    282: ("Restricted deposit reconciliation", "TD-7249", "North basin liquidity reserve", "USD 27,418,650", "18 Dec 2025"),
    311: ("Closing control exceptions", "CE-3311", "Unreleased closing adjustments", "USD 381,420", "29 Dec 2025"),
}


def table_page(pdf, page: int, facts: tuple[str, ...]) -> None:
    title, ref, label, amount, date = facts
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(62, 680, title)
    pdf.setFont("Helvetica", 10)
    pdf.drawString(62, 653, "Year-end control balances for the selected portfolio. Amounts are denominated in US dollars.")
    rows = [["Reference", "Control line", "Amount", "Review date"]]
    rows.extend([[f"RV-{page * 100 + i}", f"Supporting account {i}", f"USD {page * 13_731 + i * 112_117:,}", "31 Dec 2025"]
                 for i in range(1, 5)])
    rows.insert(3, [ref, label, amount, date])
    table = Table(rows, colWidths=[75, 211, 112, 89], rowHeights=25)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E3EDF4")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), .5, colors.HexColor("#688193")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    table.wrapOn(pdf, 490, 200)
    table.drawOn(pdf, 62, 472)
    pdf.drawString(62, 444, "Control amounts are presented separately because their recognition dates differ.")


def scanned_page(pdf) -> None:
    scan = Image.new("RGB", (1500, 1900), "white")
    draw = ImageDraw.Draw(scan)
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 52)
    body = ImageFont.truetype("DejaVuSans.ttf", 35)
    draw.text((125, 140), "Signed deposit confirmation", fill="black", font=title)
    for line, text in enumerate([
        "Alder Coast Water Authority, FY 2025",
        "Independent treasury review record",
        "Confirmation SC-9273 was received on 15 December 2025.",
        "The custody fee was USD 18,420.",
        "Verified by the treasury reconciliation team.",
    ]):
        draw.text((125, 300 + line * 110), text, fill="black", font=body)
    pdf.drawImage(ImageReader(scan), 0, 0, width=612, height=792)


def build_report(path: Path) -> None:
    pdf = canvas.Canvas(str(path), pagesize=letter, invariant=1)
    pdf.setTitle("Alder Coast Water Authority - Annual Financial and Operations Report 2025 - Synthetic")
    pdf.setAuthor("Fictional acceptance-test data")
    for page in range(1, 319):
        if page == 79:
            pdf.showPage()
            continue
        if page == 273:
            scanned_page(pdf)
            pdf.showPage()
            continue
        chapter_id = min((page - 1) // 27, len(CHAPTERS) - 1)
        chapter, topics = CHAPTERS[chapter_id]
        pdf.setFont("Helvetica-Bold", 21)
        pdf.drawCentredString(306, 737, chapter)
        if page in TABLES:
            table_page(pdf, page, TABLES[page])
        else:
            topic = topics[(page - 1) % len(topics)]
            heading = "Certification and Closeout" if page == 318 else f"{topic.title()} Review {page}"
            pdf.setFont("Helvetica-Bold", 15)
            pdf.drawString(62, 696, heading)
            if page == 1:
                paragraphs = [
                    "Alder Coast Water Authority | Annual Financial and Operations Report | Fiscal Year 2025",
                    "This is a synthetic report. The authority, counterparties, records and amounts are fictional.",
                    "The report documents operating performance, review controls and audited financial schedules.",
                ]
            elif page == 318:
                paragraphs = [
                    "The board approved closeout under certificate CF-6318 on 30 January 2026.",
                    "The remote-basin contingency earmark certified for transfer was USD 3,206,175.",
                    "Revisions after certification require a new governance approval and a revised closing entry.",
                ]
            else:
                district = ("Granite Reach", "Alder Quay", "Cedar Narrows", "Foxwater", "Larch Sound")[page % 5]
                paragraphs = [
                    f"The {district} review team assessed {topic} for period {(page % 12) + 1}, fiscal year 2025.",
                    f"The control register covered {95 + page * 7:,} records and flagged {(page * 19) % 77 + 2} exceptions.",
                    f"The approved operating provision was USD {180_050 + page * 12_109:,} before quarterly adjustments.",
                    f"Action AC-{8800 + page} assigns reconciliation follow-up to the {chapter.lower()} team.",
                    f"A sample of {(page * 11) % 100 + 20} source records supported the internal review. Open exceptions "
                    "remain assigned to the responsible officers until the next reporting cycle.",
                ]
            pdf.setFont("Helvetica", 10)
            y = 663
            for paragraph in paragraphs:
                for line in wrap(paragraph, width=97):
                    pdf.drawString(62, y, line)
                    y -= 17
                y -= 8
        pdf.setFont("Helvetica", 9)
        pdf.drawString(62, 48, f"Alder Coast Water Authority | FY 2025 | Synthetic | PDF page {page}")
        pdf.showPage()
    pdf.save()


def build_companion(path: Path) -> None:
    """An independently authored inspection and control register."""
    pdf = canvas.Canvas(str(path), pagesize=letter, invariant=1)
    pdf.setTitle("Granite Reach Utilities - Independent Control Inspection Register - Synthetic")
    pdf.setAuthor("Fictional acceptance-test data")
    sections = ("Records Sampling", "Flow Meter Inspection", "District Asset Review", "Maintenance Controls",
                "Payment Verification", "Delegated Approvals", "Counterparty Records", "Custody Tests", "Closing Review")
    sites = ("Hawthorn Intake", "North Basin", "Sawtooth Junction", "West Catchment", "Cedar Lift Station")
    for page in range(1, 307):
        section = sections[(page - 1) // 34]
        pdf.setFont("Helvetica-Bold", 21)
        pdf.drawCentredString(306, 737, section)
        pdf.setFont("Helvetica-Bold", 14)
        pdf.drawString(62, 696, f"Inspection record {page} · {sites[page % len(sites)]}")
        pdf.setFont("Helvetica", 10)
        if page == 1:
            lines = ["Granite Reach Utilities | Independent Control Inspection Register",
                     "Every organization, identifier, observation and financial amount in this file is fictional.",
                     "The register pairs field-inspection notes with a separate financial control sign-off."]
        elif page == 268:
            lines = ["For reserve record TD-7249, the North Basin custody control passed independent verification.",
                     "The custody review was signed by the inspection team on 19 December 2025.",
                     "The sign-off covered custody evidence and delegation. Financial balances are reported separately."]
        elif page == 306:
            lines = ["The final handover certificate is GR-8306.",
                     "The inspector accepted 47 calibration files and placed 3 cases on hold for second review.",
                     "The three cases remain open until the meter laboratory submits its confirmations."]
        else:
            lines = [f"The inspector sampled {8 + page % 31} records for {section.lower()}.",
                     f"The site team closed {(page * 7) % 13} follow-up checks under reference CI-{2000 + page}.",
                     "Where a check could not be completed, the evidence file retained the reason and responsible owner."]
        for i, line in enumerate(lines):
            pdf.drawString(62, 663 - i * 24, line)
        pdf.setFont("Helvetica", 9)
        pdf.drawString(62, 48, f"Granite Reach Utilities | Synthetic | PDF page {page}")
        pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--companion", action="store_true")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    (build_companion if args.companion else build_report)(args.output)
