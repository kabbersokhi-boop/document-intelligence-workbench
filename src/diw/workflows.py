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


def decide_fields(fields: list[dict], summary: str) -> dict:
    """Accept a field only when its citation is real and its quote is in that chunk.

    `pass` means every field was accepted. `review` means the summary or some
    fields survived and at least one field was rejected. `fail` means nothing
    grounded remains.
    """

    accepted: list[dict] = []
    rejected: list[dict] = []
    for field in fields:
        quote = str(field.get("quote") or "").strip()
        grounded = bool(field.get("grounded"))
        verified = bool(field.get("quote_verified"))
        if grounded and (verified or not quote):
            accepted.append(field)
            continue
        if quote and not verified:
            reason = "The quote was not found in the cited chunk."
        elif not field.get("citation_ids"):
            reason = "The field had no citation in the retrieved chunks."
        else:
            reason = "The field was not grounded in a retrieved chunk."
        rejected.append({**field, "reason": reason})
    cited_summary = "[" in summary and "]" in summary
    if accepted and not rejected:
        decision = "pass"
    elif accepted or cited_summary:
        decision = "review"
    else:
        decision = "fail"
    notes = []
    if rejected:
        notes.append(
            f"Workflow {decision}: rejected {len(rejected)} field{'s' if len(rejected) != 1 else ''}."
        )
    else:
        notes.append(f"Workflow {decision}: {len(accepted)} field{'s' if len(accepted) != 1 else ''} accepted.")
    return {
        "decision": decision,
        "accepted_fields": accepted,
        "rejected_fields": rejected,
        "notes": notes,
    }
