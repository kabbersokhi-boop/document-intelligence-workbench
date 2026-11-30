"""Canonical text for the sample agreement.

The PDF generator and the retrieval eval both use these strings, so a
parser regression and a retriever regression fail for the same reason.
"""

from __future__ import annotations

from diw.types import ParsedBlock

TITLE = "Master Services Agreement"
PARTIES_HEADING = "1. Parties"
PARTIES = (
    'This Master Services Agreement is between Northwind Analytics Ltd ("Provider") '
    'and Helios Clinics Group ("Customer").'
)
TERM_HEADING = "2. Term"
TERM = "The initial term is 12 months beginning 1 March 2026."
FEES_HEADING = "3. Fees"
FEE_CAPTION = "Table 1. Fee schedule"
FEE_COLUMNS = ["Service", "Unit", "Monthly fee (USD)"]
FEE_ROWS = [
    ["Intake automation", "clinic", "1200"],
    ["Document review", "packet", "450"],
    ["Priority support", "month", "300"],
]
PAYMENT_HEADING = "4. Payment"
PAYMENT = "Invoices are payable Net 15. A late fee of 1.5% per month applies to overdue balances."
TERMINATION_HEADING = "5. Termination"
TERMINATION = "Either party may terminate for convenience with 30 days' written notice."

SCANNED_NOTICE = (
    "Notice of renewal. Northwind Analytics will renew the Helios Clinics agreement "
    "on 1 March 2027 unless written notice is given 30 days before."
)


def agreement_blocks() -> list[ParsedBlock]:
    """Blocks in the shape Docling should produce for samples/services_agreement.pdf."""

    return [
        ParsedBlock("heading", TITLE, page=1, level=1),
        ParsedBlock("heading", PARTIES_HEADING, page=1, level=2),
        ParsedBlock("text", PARTIES, page=1),
        ParsedBlock("heading", TERM_HEADING, page=1, level=2),
        ParsedBlock("text", TERM, page=1),
        ParsedBlock("heading", FEES_HEADING, page=2, level=2),
        ParsedBlock("caption", FEE_CAPTION, page=2),
        ParsedBlock(
            "table",
            FEE_CAPTION,
            page=2,
            table_columns=list(FEE_COLUMNS),
            table_rows=[list(row) for row in FEE_ROWS],
        ),
        ParsedBlock("heading", PAYMENT_HEADING, page=2, level=2),
        ParsedBlock("text", PAYMENT, page=2),
        ParsedBlock("heading", TERMINATION_HEADING, page=3, level=2),
        ParsedBlock("text", TERMINATION, page=3),
    ]


QUESTIONS = [
    {
        "id": "fee",
        "question": "What is the monthly fee for document review?",
        "must_contain": ["450", "document review"],
        "page": 2,
        "kind": "table",
    },
    {
        "id": "late",
        "question": "What late fee applies to overdue balances?",
        "must_contain": ["1.5%"],
        "page": 2,
        "kind": "text",
    },
    {
        "id": "parties",
        "question": "Who are the parties to the agreement?",
        "must_contain": ["northwind", "helios"],
        "page": 1,
        "kind": "text",
    },
]
