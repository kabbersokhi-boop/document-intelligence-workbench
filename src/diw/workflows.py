"""Class-specific extraction instructions.

The classifier picks the instruction. The model still has to cite chunks, and
parser tables are copied unchanged by the extractor. Running this is explicit:
ingest does not call an LLM.
"""

from __future__ import annotations

INSTRUCTIONS: dict[str, str] = {
    "invoice": (
        "Extract the invoice number, the supplier, the bill-to party, the purchase order, "
        "the invoice date, payment terms, each line description with quantity and amount, tax, and total due."
    ),
    "contract": (
        "Extract the parties, effective date, term, each fee, payment terms, late fee, and termination notice."
    ),
    "technical": (
        "Extract part numbers, vendors, tolerances, unit costs, which parts are critical, "
        "operating limits, and the calibration interval and reference."
    ),
    "procedure": (
        "Extract each queue with its first-response and resolution targets, the escalation rule, "
        "and the maintenance window."
    ),
    "report": (
        "Extract the reporting period, each site metric, the finding that compares sites, "
        "and any note that changes how a figure should be read."
    ),
    "form": "Extract each labelled field and the value written on it. Leave a field blank when it is empty.",
    "correspondence": "Extract the sender, the recipient, the date, and the request or decision.",
    "other": "Extract dates, amounts, named parties, and obligations that the text states.",
}


def instruction_for(classification: str) -> str:
    return INSTRUCTIONS.get(classification, INSTRUCTIONS["other"])
