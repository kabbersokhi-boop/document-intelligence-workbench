"""Small text helpers shared by chunking, retrieval, and citation checks."""

from __future__ import annotations

import math
import re

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?%?")


def tokenize(text: str) -> list[str]:
    """Lowercase tokens that keep decimals and a trailing percent (1.5%)."""

    return _TOKEN.findall(text.lower())


def collapse(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def cell_str(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).replace("\x00", "").strip()


def markdown_table(columns: list[str], rows: list[list[str]]) -> str:
    """Markdown table without a tabulate dependency. Pipes in cells are escaped."""

    headers = [cell_str(col) or f"col_{i + 1}" for i, col in enumerate(columns)]
    if not headers:
        headers = ["value"]

    def esc(value: object) -> str:
        return cell_str(value).replace("\n", " ").replace("|", "\\|")

    lines = [
        "| " + " | ".join(esc(col) for col in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    width = len(headers)
    for row in rows:
        padded = list(row) + [""] * (width - len(row))
        lines.append("| " + " | ".join(esc(padded[i]) for i in range(width)) + " |")
    return "\n".join(lines)


def quote_in_text(quote: str, text: str) -> bool:
    """True when a short quote survives whitespace and case folding."""

    needle = collapse(quote).casefold()
    if len(needle) < 8:
        return False
    return needle in collapse(text).casefold()
