"""Expand a follow-up question before retrieval.

The generator still sees the user's words. Retrieval was using only the newest
question, so "what did it cost?" lost the part number from the previous turn.
"""

from __future__ import annotations

import re

_REFERENCE = re.compile(
    r"\b(it|its|that|this|those|they|them|these|the same|above|previous|that part|that invoice|that fee)\b",
    re.IGNORECASE,
)


def expand_followup(question: str, history: list[dict] | None) -> str:
    if not history or not _REFERENCE.search(question or ""):
        return question
    prior = [
        str(item.get("content") or "").strip()
        for item in history
        if item.get("role") == "user" and str(item.get("content") or "").strip()
    ]
    if not prior:
        return question
    return f"{prior[-1]} {question.strip()}"
