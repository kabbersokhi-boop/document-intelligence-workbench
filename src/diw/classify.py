"""Lightweight document classification from the first pages of parsed text.

This is a cue counter, not a model. It is deterministic and runs even when
no LLM key is configured. Ambiguous documents stay "other".
"""

from __future__ import annotations

from diw.types import ParsedBlock

_CUES: dict[str, tuple[str, ...]] = {
    "invoice": ("invoice", "amount due", "bill to", "subtotal", "unit price", "qty", "remit to"),
    "contract": (
        "agreement",
        "parties",
        "whereas",
        "termination",
        "governing law",
        "effective date",
        "for convenience",
    ),
    "report": ("executive summary", "findings", "methodology", "appendix", "abstract", "operations report"),
    "technical": ("specification", "tolerance", "calibrat", "ingress", "part number", "technical report", "table structure"),
    "procedure": ("runbook", "escalation", "first response", "on-call", "resolution target"),
    "form": ("please complete", "signature", "date of birth", "checkbox"),
    "correspondence": ("dear ", "sincerely", "regards", "to whom it may concern"),
}
_ORDER = ("invoice", "contract", "technical", "procedure", "report", "form", "correspondence")


def classify_blocks(blocks: list[ParsedBlock]) -> tuple[str, str]:
    sample = " ".join(block.text for block in blocks[:40] if block.text).lower()
    sample = " ".join(sample.split())
    if not sample:
        return "other", "No extractable text to classify."

    scores = {label: sum(1 for cue in cues if cue in sample) for label, cues in _CUES.items()}
    best = max(_ORDER, key=lambda label: (scores[label], -_ORDER.index(label)))
    if scores[best] < 2:
        return "other", "Not enough distinctive cues to classify this document."
    matched = [cue for cue in _CUES[best] if cue in sample]
    reason = f"Matched {', '.join(matched)}."
    return best, reason
