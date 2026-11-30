"""Helios Clinics corpus: one company, four hard documents.

The strings here are the contract between the PDF generator and the eval.
A retrieval test fails when the chunk that holds the fact is not retrieved.
"""

from __future__ import annotations

PARTS_TITLE = "Helios Intake Sensor Specification HS-440"
PARTS_COLUMNS = ["Part", "Vendor", "Tolerance", "Unit cost USD", "Critical"]
PARTS_ROWS = [
    ["HS-440-A sensor head", "Northwind Analytics", "±0.05 mm", "86.40", "yes"],
    ["HS-440-B cable harness", "Vanta Cable", "±2 mm", "12.15", "no"],
    ["HS-440-C face seal", "Helios Clinics", "Shore 70A", "4.80", "yes"],
]
PARTS_ENV = "The sensor operates from -10 C to 55 C and is rated ingress IP67 when the face seal is seated."
PARTS_CAL = "Calibrate every 90 days against a reference mass of 2.500 kg. Record the deviation in the device log."

INVOICE_TEXT = (
    "From: Northwind Analytics Ltd\n"
    "Invoice number: INV-2026-1844\n"
    "Bill to: Helios Clinics Group\n"
    "Purchase order: PO-7781\n"
    "Date: 12 March 2026\n"
    "Payment terms: Net 15\n"
    "Description | Qty | Amount USD\n"
    "HS-440-A sensor head | 6 | 518.40\n"
    "Document review packet | 12 | 5400.00\n"
    "Tax |  | 473.47\n"
    "Total due |  | 6391.87\n"
)

RUNBOOK_TITLE = "Helios Clinic Operations Runbook"
RUNBOOK_COLUMNS = ["Queue", "First response", "Resolution target"]
RUNBOOK_ROWS = [
    ["Priority support", "15 minutes", "4 hours"],
    ["Document review", "1 business day", "3 business days"],
    ["Intake automation", "30 minutes", "8 hours"],
]
RUNBOOK_ESCALATION = (
    "Escalation. Page the on-call lead when a priority support ticket has had no first response for 15 minutes."
)
RUNBOOK_MAINTENANCE = "Planned maintenance is Sundays 02:00-04:00 UTC. Intake automation is read-only during that window."

REPORT_TITLE = "Helios Clinics Group Q3 2026 Operations Report"
REPORT_COLUMNS = ["Site", "Appointments", "No-show rate", "Recovered revenue USD"]
REPORT_ROWS = [
    ["Austin", "1840", "6.2%", "91200"],
    ["Denver", "960", "11.4%", "40750"],
    ["Tampa", "1510", "4.8%", "120430"],
]
REPORT_FINDING = (
    "Findings. Denver is the only site whose no-show rate is above 10 percent. "
    "Tampa recovered the most revenue, 120430 USD."
)
REPORT_NOTE = (
    "Recovered revenue counts collected no-show fees plus rebooked visits. It is not gross charges."
)

# Questions the library must answer from the right document and chunk type.
LIBRARY_QUESTIONS = [
    {
        "id": "tolerance",
        "question": "What is the machining tolerance of the HS-440-A sensor head?",
        "must_contain": ["0.05", "hs-440-a"],
        "filename": "helios_parts_spec.pdf",
        "kind": "table",
    },
    {
        "id": "calibration",
        "question": "How often is the HS-440 sensor calibrated, and against what reference mass?",
        "must_contain": ["90 days", "2.500"],
        "filename": "helios_parts_spec.pdf",
        "kind": "text",
    },
    {
        "id": "invoice_total",
        "question": "What is the total due on invoice INV-2026-1844?",
        "must_contain": ["6391.87"],
        "filename": "helios_invoice_scan.pdf",
        "kind": "any",
    },
    {
        "id": "sla",
        "question": "What is the resolution target for the priority support queue?",
        "must_contain": ["4 hours", "priority support"],
        "filename": "helios_ops_runbook.pdf",
        "kind": "table",
    },
    {
        "id": "noshow",
        "question": "Which clinic site had a no-show rate above 10 percent in Q3 2026, and what was the rate?",
        "must_contain": ["denver", "11.4%"],
        "filename": "helios_q3_report.pdf",
        "kind": "table",
    },
    {
        "id": "cross_doc",
        "question": "Which invoice number bills Helios for the HS-440-A sensor head, and who issued it?",
        "must_contain": ["inv-2026-1844", "northwind"],
        "filename": "helios_invoice_scan.pdf",
        "kind": "any",
    },
]

# Checked against a Docling parse of samples/corpus/docling_technical_report.pdf.
# The abstract chunk contains both facts. The paper's tables do not survive as clean grids.
PAPER_QUESTION = {
    "id": "paper_license",
    "question": "What license is Docling released under, and which model does it use for table structure?",
    "must_contain": ["mit", "tableformer"],
    "filename": "docling_technical_report.pdf",
    "kind": "any",
}
