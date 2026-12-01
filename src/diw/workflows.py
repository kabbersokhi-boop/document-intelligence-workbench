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
    "purchase_order": (
        "Extract the purchase order number and date, buyer, supplier, each ordered item identifier and "
        "description, quantity, unit of measure, agreed unit price and currency, and delivery requirements "
        "including delivery location, date, and terms when stated. Keep quantities and prices tied to each item."
    ),
    "contract": (
        "Extract the parties, effective date, term, each fee, payment terms, late fee, and termination notice."
    ),
    "technical": (
        "Extract part numbers, vendors, tolerances, unit costs, which parts are critical, "
        "operating limits, and the calibration interval and reference."
    ),
    "technical_catalogue": (
        "Extract product families and identifiers, dimensions and units, materials, grades, finishes, "
        "standards, and specification limitations. Label ranges and separately listed options. "
        "Report a combination only when an explicit row or statement ties its attributes to the same product. "
        "Record missing evidence and stated limits without certifying engineering suitability."
    ),
    "material_test_certificate": (
        "Extract the certificate number, material grade, heat or batch number, chemical composition with units, "
        "mechanical test results with units, test standards, and the issuer's reported compliance. "
        "Tie each result to its heat or batch and distinguish limits from measured values. "
        "Attribute any compliance statement to the issuer. Do not certify material compliance."
    ),
    "quality_inspection_report": (
        "Extract the inspection date, item identifiers, measured values and units, tolerances, "
        "reported results and nonconformities. Keep results and tolerances tied to the inspected item "
        "and report its recorded disposition without independently certifying acceptability."
    ),
    "financial_report": (
        "Extract the entity, reporting period, reporting basis, currency and scale, and the stated revenue, "
        "profitability and cash flow measures. Distinguish quarterly and annual results, comparatives, "
        "guidance, reported and adjusted measures, and qualifications in notes."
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


def decide_fields(fields: list[dict], summary: str, *, required: list[str] | None = None) -> dict:
    """Accept a field only when the quote supports the value.

    A citation and a matching quote are not enough when the number, the unit,
    or the table row is wrong. An interpretation that is not a checked number
    or unit goes to review. `pass` requires every field to be supported and
    every required name to be present.
    """

    accepted: list[dict] = []
    rejected: list[dict] = []
    held: list[dict] = []
    for field in fields:
        quote = str(field.get("quote") or "").strip()
        grounded = bool(field.get("grounded"))
        verified = bool(field.get("quote_verified"))
        status = field.get("support_status")
        if grounded and verified and status == "supported":
            accepted.append(field)
            continue
        if status == "unverified_interpretation" and verified and field.get("citation_ids"):
            held.append({**field, "reason": field.get("support_reason") or "The value is an interpretation that was not verified."})
            continue
        if not field.get("citation_ids"):
            reason = "The field had no citation in the retrieved chunks."
        elif status == "unsupported":
            reason = str(field.get("support_reason") or "The quote does not support the extracted value.")
        elif status == "missing_quote" or not quote:
            reason = "The field has no evidence quote."
        elif quote and not verified:
            reason = "The quote was not found in the cited chunk."
        else:
            reason = "The field was not grounded in a retrieved chunk."
        rejected.append({**field, "reason": reason})
    cited_summary = "[" in summary and "]" in summary
    missing_required = []
    if required:
        accepted_names = " ".join(str(field.get("name") or "").casefold() for field in accepted)
        missing_required = [name for name in required if name.casefold() not in accepted_names]
    if accepted and not rejected and not held and not missing_required:
        decision = "pass"
    elif accepted or held or cited_summary or missing_required:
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
    if held:
        notes.append(f"{len(held)} field(s) need review because the wording was not verified.")
    if missing_required:
        notes.append("Missing required fields: " + ", ".join(missing_required) + ".")
    return {
        "decision": decision,
        "accepted_fields": accepted,
        "rejected_fields": rejected + held,
        "notes": notes,
    }
