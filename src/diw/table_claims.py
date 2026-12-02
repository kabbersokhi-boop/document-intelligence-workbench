"""Check cited ordering claims against comparable cells within each table group."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
import re

from diw.numeric import normalized
from diw.types import Chunk

_BETWEEN = re.compile(r"\b(?:is|are|lies?|falls?|sits?|tracks?|stays?|remains?)\s+(?:always\s+)?between\s+(.+?)\s+and\s+(.+)", re.I)
_CITE = re.compile(r"\[((?:c|s)\d+)\]")
_HEADER_UNIT = re.compile(r"\s*\(([a-z]+(?:[/·][a-z]+)*|%)\)\s*$", re.I)
_NUMBER = re.compile(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?")
_SUFFIX = {"load", "loads", "value", "values", "rate", "rating"}


def _terms(phrase: str) -> set[str]:
    return {"capacity" if word == "cap" else word for word in re.findall(r"[a-z][a-z0-9]*", phrase.casefold())
            if word not in _SUFFIX}


def _columns(chunk: Chunk, phrases: list[str]):
    groups = defaultdict(list)
    for index, heading in enumerate(chunk.table_columns or []):
        match = _HEADER_UNIT.search(heading)
        if not match:
            continue
        label = heading[:match.start()]
        # Parsed multi-level grids use "group.measure" headers. A terminal
        # abbreviation dot does not supply a group of its own.
        group, dot, metric = label.partition(".")
        if not dot or not metric.strip():
            group, metric = "", label
        terms = _terms(metric)
        if terms:
            groups[group].append((index, match[1].casefold(), terms))

    for group, columns in groups.items():
        matched = []
        for phrase in phrases:
            choices = [(index, unit) for index, unit, terms in columns if terms <= _terms(phrase)]
            if len(choices) != 1:
                break
            matched.append(choices[0])
        if len(matched) == 3 and len({unit for _, unit in matched}) == 1 and len({pos for pos, _ in matched}) == 3:
            yield group, [index for index, _ in matched]


def _named(text: str, label: str) -> bool:
    words = re.findall(r"\w+", label.casefold())
    return bool(words) and bool(re.search(r"(?<!\w)" + r"[\W_]+".join(map(re.escape, words)) + r"(?!\w)", text.casefold()))


def _contradicted(claim: str, phrases: list[str], chunk: Chunk) -> tuple[str, str] | None:
    rows = chunk.table_rows or []
    named = [row for row in rows if row and _named(claim, row[0])]
    if not named and len(rows) == 1:
        named = rows
    candidates = list(_columns(chunk, phrases))
    explicit_groups = {group for group, _ in candidates if group and _named(claim, group)}
    # If a grade or period is named, check just that group.
    for row in named:
        for group, columns in candidates:
            if explicit_groups and group not in explicit_groups:
                continue
            if any(index >= len(row) or not _NUMBER.fullmatch(row[index].strip()) for index in columns):
                continue
            value, bound1, bound2 = (Decimal(row[index].strip().replace(",", "")) for index in columns)
            if not min(bound1, bound2) <= value <= max(bound1, bound2):
                return row[0], group
    return None


def table_order_warnings(text: str, citations: dict[str, Chunk]) -> list[str]:
    warnings = []
    for line in text.splitlines():
        for part in re.split(r"(?<=\])\.\s+", normalized(line)):
            refs = _CITE.findall(part)
            claim = _CITE.sub("", part).strip()
            relation = _BETWEEN.search(claim)
            if not relation or not refs:
                continue
            subject = re.split(r"[,;]\s+", claim[:relation.start()])[-1]
            phrases = [subject, relation[1], relation[2]]
            for ref in dict.fromkeys(refs):
                chunk = citations.get(ref)
                conflict = _contradicted(claim, phrases, chunk) if chunk else None
                if conflict:
                    row, group = conflict
                    scope = f"{row} ({group})" if group else row
                    warnings.append(f"Table interpretation to review: the cited values for {scope} contradict the stated ordering [{ref}].")
                    break
    return list(dict.fromkeys(warnings))
