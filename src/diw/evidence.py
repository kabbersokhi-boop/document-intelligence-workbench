"""Local evidence for exact lookups and relationships across selected files."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from decimal import Decimal
from heapq import nsmallest
from itertools import combinations
from pathlib import Path

from diw.textutil import collapse, markdown_table, tokenize
from diw.types import Chunk, DocumentRecord, Hit


_DASHES = str.maketrans("‑–—−", "----")
_IDENTIFIER = re.compile(r"\b[a-z0-9]+(?:[-/][a-z0-9]+)+\b|\b[a-z]{1,10}\d[a-z0-9]*\b", re.I)
_REFERENCE = re.compile(
    r"\b(?:purchase order|invoice|contract|agreement|work order|report|part|serial|lot|reference|po)"
    r"\s+(?:number\s*|no\.?\s*|id\s*)?(?:[:#]\s*)?(\d{4,}[a-z]?)\b", re.I,
)
_PAGE = re.compile(r"\b(?:pages?|p\.)\s*(\d{1,4})(?:\s*(?:[-–—]|to)\s*(\d{1,4}))?\b", re.I)
_COMPARE = re.compile(
    r"\b(?:relat(?:e[ds]?|ion(?:ship)?)|connect(?:ed|ion)?|compar\w*|cross[- ]referenc\w*|"
    r"reconcil\w*|contradict\w*|discrepanc\w*|in common|overlap|differ\w*|same (?:part|vendor|item|supplier)|"
    r"consistent (?:with|across)|link(?:ed|s)?|ties?|tie into|match(?:es|ing)?|same thing|agree|conflict\w*|"
    r"both documents)\b", re.I,
)
_CLAUSES = re.compile(
    r"[;?\n]+|\b(?:and|also|then)\s+(?=(?:what|which|where|when|who|how|list|state|report|include|give)\b)",
    re.I,
)
_NAME = re.compile(
    r"\b(?:[A-Z][\w&’'-]*\s+){1,4}"
    r"(?:Inc\.?|LLC|LLP|Ltd\.?|Limited|Corp\.?|Co\.?|Corporation|Company|Group|Bank|Clinic[s]?|Systems|Authority|"
    r"Universit(?:y|ies)|Laborator(?:y|ies)|Foundation|Holdings|Services|Industries|GmbH|PLC)\b"
)
_ROLE = re.compile(r"(?:^|\n)\s*(?:vendor|supplier|bill to|customer|client|buyer|seller|issued by|contractor|manufacturer)"
                   r"\s*:\s*([^\n;|]{3,70})", re.I)
_ORG_COLUMN = re.compile(r"\b(?:vendor|supplier|bill to|customer|client|buyer|seller|manufacturer|contractor|organization)\b", re.I)
_LABEL_COLUMN = re.compile(r"\b(?:line item|item|part|component|description|product|service|account|metric|indicator)\b", re.I)
_REF_COLUMN = re.compile(r"\b(?:purchase order|invoice|contract|agreement|work order|serial|reference|part number|po)\b", re.I)
_MEASURE = re.compile(r"(?<!\w)(?:\d[\d,]*(?:\.\d+)?\s*(?:%|[A-Za-z]{1,6}\b)?|[$€£₹]\s*\d[\d,.]*)")
_NUMBER = re.compile(r"([+-]?\d[\d,]*(?:\.\d+)?)")
_WORD = re.compile(r"[a-z]{2,}")
_STOP = set("a an the on in of to for and or is are was were be been this that those it its their from by with "
            "what which where who how when much many identify give tell show compare versus report state value "
            "use used table page section chapter document documents please about has have had does do did".split())


def identifiers(text: str) -> set[str]:
    normalized = text.casefold().translate(_DASHES)
    codes = {
        match.group() for match in _IDENTIFIER.finditer(normalized)
        if 4 <= len(match.group()) <= 40 and any(ch.isalpha() for ch in match.group())
        and any(ch.isdigit() for ch in match.group())
    }
    codes.update(match.group(1) for match in _REFERENCE.finditer(normalized))
    return codes


def query_terms(query: str) -> set[str]:
    return {word for word in tokenize(query) if word not in _STOP and len(word) > 1}


def requested_pages(query: str, page_count: int) -> set[int]:
    pages = set()
    for match in _PAGE.finditer(query):
        start = int(match.group(1))
        end = int(match.group(2) or start)
        if 0 < start <= end <= page_count and end - start < 12:
            pages.update(range(start, end + 1))
    if re.search(r"\b(?:final|last) (?:pdf )?page\b", query, re.I):
        pages.add(page_count)
    return pages


def question_parts(query: str) -> list[str]:
    pieces = [piece.strip() for piece in _CLAUSES.split(query) if query_terms(piece.strip())]
    return pieces[:4] if len(pieces) > 1 else []



_TOPIC_LIST = re.compile(
    r"\b(?:identify|establish|cover(?:ing)?|list|address|report|including)\s+([^.!?\n]+)", re.I,
)
_TOPIC_STOP = {
    "applicable", "available", "described", "documented", "information", "original",
    "relevant", "requested", "selected", "stated", "option", "options", "alternatives", "variants",
}
_DIMENSIONS = re.compile(r"(?<!\w)([a-z]*\d+(?:\.\d+)?)\s*[x×]\s*(\d+(?:\.\d+)?)(?![\d.])", re.I)


def dimension_keys(text: str) -> set[tuple[str, str]]:
    return set(_DIMENSIONS.findall(text.casefold()))


def requested_topics(question: str) -> list[str]:
    """Recognize explicit topic lists without splitting a product specification."""
    for match in _TOPIC_LIST.finditer(question):
        listing = match[1]
        if "," not in listing:
            continue
        parts = re.split(r",\s*(?:and\s+)?|\s+and\s+(?=[a-z])", listing, flags=re.I)
        topics = [part.strip() for part in parts if topic_terms(part)]
        if len(topics) >= 3:
            return topics[:8]
    return []


def topic_terms(text: str) -> set[str]:
    words = query_terms(text) - _TOPIC_STOP
    return {word[:-1] if len(word) > 4 and word.endswith("s") and not word.endswith("ss") else word
            for word in words if word.isalpha() or any(char.isalpha() for char in word)}


def topic_overlap(terms: set[str], chunk: Chunk) -> int:
    return len(terms & topic_terms(f"{chunk.section_label} {chunk.text}"))


def topic_neighbors(anchor: Hit, record: DocumentRecord) -> list[Hit]:
    """Supply adjacent same-page blocks when a topic asks for a list or sequence."""
    for index, chunk in enumerate(record.chunks):
        if chunk.chunk_id == anchor.chunk.chunk_id:
            return [
                Hit(neighbor, 0.0, None, None, doc_id=anchor.doc_id, filename=anchor.filename)
                for neighbor in record.chunks[max(index - 1, 0):index + 3]
                if neighbor is not chunk and neighbor.page_start == chunk.page_start
                and neighbor.page_end == chunk.page_end
            ]
    return []


def compare_requested(question: str) -> bool:
    return bool(_COMPARE.search(question))


def row_excerpt(chunk: Chunk, rows: list[list[str]]) -> Chunk:
    columns = chunk.table_columns or []
    caption = chunk.text.split("\n|", 1)[0].strip() if not chunk.text.startswith("|") else ""
    grid = markdown_table(columns, rows)
    return replace(chunk, text=f"{caption}\n{grid}" if caption else grid, table_rows=rows)


def focus_row(chunk: Chunk, query: str) -> Chunk:
    """Keep a matched row and its headings together when the table spans many rows."""
    rows = chunk.table_rows or []
    if len(rows) <= 2 or re.search(r"\b(?:all|every|complete|entire) (?:the )?(?:rows?|items?|entries|table)\b", query, re.I):
        return chunk
    codes, terms = identifiers(query), query_terms(query)
    scored = []
    for pos, row in enumerate(rows):
        text = " ".join(row)
        matched = identifiers(text) & codes
        score = 8 * len(matched) + len(query_terms(text) & terms)
        if score:
            scored.append((score, -pos, row))
    if not scored:
        return chunk
    top = sorted(scored, reverse=True)[:3]
    threshold = top[0][0] / 2
    return row_excerpt(chunk, [row for score, _, row in sorted(top, key=lambda item: -item[1]) if score >= threshold])


@dataclass(frozen=True)
class EvidencePair:
    label: str
    left: Hit
    right: Hit


def _named(text: str) -> set[str]:
    return {collapse(match.group().strip(" .")).casefold() for match in _NAME.finditer(text)} | {
        collapse(match.group(1).strip(" .")).casefold() for match in _ROLE.finditer(text)
    }


def _anchors(text: str) -> set[tuple[str, str]]:
    return {("identifier", value) for value in identifiers(text)} | {("organization", name) for name in _named(text)}


def _record_anchors(record: DocumentRecord, terms: set[str]) -> dict[tuple[str, str], tuple[int, Chunk]]:
    found: dict[tuple[str, str], tuple[int, Chunk]] = {}
    counts: Counter = Counter()
    for original in record.chunks:
        observations = {key: (1, original) for key in _anchors(original.text)} if not original.table_rows else {}
        for row in original.table_rows or []:
            keys = _anchors(" ".join(row))
            for heading, cell in zip(original.table_columns or [], row):
                label = collapse(cell).casefold()
                words = set(_WORD.findall(label)) - _STOP
                if _REF_COLUMN.search(heading) and re.fullmatch(r"\d{4,}[a-z]?", label):
                    keys.add(("identifier", label))
                if len(label) < 4 or len(label) > 70 or not words:
                    continue
                if _ORG_COLUMN.search(heading):
                    keys.add(("organization", label))
                elif _LABEL_COLUMN.search(heading) and len(words) >= 2 and not identifiers(label):
                    keys.add(("table label", label))
            new_keys = keys - observations.keys()
            if new_keys:
                excerpt = row_excerpt(original, [row])
                observations.update({key: (3, excerpt) for key in new_keys})
        counts.update(observations.keys())
        for key, (weight, chunk) in observations.items():
            entry = (weight + min(4, len(query_terms(chunk.text) & terms)), chunk)
            if key not in found or entry[0] > found[key][0]:
                found[key] = entry
    return {key: (weight - min(3, counts[key] - 1), chunk) for key, (weight, chunk) in found.items()}


def _comparable_cells(chunk: Chunk) -> dict[str, str]:
    if len(chunk.table_rows or []) != 1:
        return {}
    values = {}
    for heading, value in zip(chunk.table_columns or [], chunk.table_rows[0]):
        label = " ".join(tokenize(heading)).replace("price", "cost").replace("quantity", "qty")
        if label and value and _MEASURE.search(value) and not _REF_COLUMN.search(heading):
            normalized = collapse(value).casefold()
            values[label] = _NUMBER.sub(lambda match: str(Decimal(match[1].replace(",", "")).normalize()), normalized)
    return values


def relationship_evidence(records: list[DocumentRecord], question: str, *, limit: int = 3) -> list[EvidencePair]:
    """Join distinctive anchors across documents and prioritize a few citable pairs."""
    requested = identifiers(question)
    terms = query_terms(question)
    by_anchor = defaultdict(list)
    for record in records:
        for key, (weight, chunk) in _record_anchors(record, terms).items():
            by_anchor[key].append((record, weight, chunk))

    ranked = []
    for (category, key), matches in by_anchor.items():
        if len(matches) < 2:
            continue
        if requested and category == "identifier" and key not in requested:
            continue
        ordered = sorted(matches, key=lambda match: (-match[1], match[0].doc_id))[:8]
        base = {"identifier": 22, "organization": 13, "table label": 11}[category]
        bonus = 12 if key in requested else min(4, len(query_terms(key) & terms))
        for left, right in combinations(ordered, 2):
            ranked.append((base + bonus + left[1] + right[1], category, key, left, right))

    # A literal title or filename in the other PDF is stronger than a coincident value.
    for target in records:
        if not target.chunks:
            continue
        title = collapse(re.sub(r"[_-]+", " ", Path(target.filename).stem)).casefold()
        if len(title) < 8 or len(title.split()) < 2:
            continue
        for source in records:
            if source.doc_id == target.doc_id:
                continue
            for chunk in source.chunks:
                body = collapse(re.sub(r"[_-]+", " ", chunk.text)).casefold()
                if re.search(rf"\b{re.escape(title)}\b", body):
                    ranked.append((40, "document title reference", title, (source, 0, chunk), (target, 0, target.chunks[0])))
                    break

    pairs = []
    seen = set()
    for _, category, key, left, right in nsmallest(64, ranked, key=lambda item: (-item[0], item[1], item[2])):
        identity = frozenset((record.doc_id, chunk.chunk_id, chunk.text) for record, _, chunk in (left, right))
        if identity in seen:
            continue
        seen.add(identity)
        hits = [Hit(chunk, 0.0, None, None, doc_id=record.doc_id, filename=record.filename)
                for record, _, chunk in (left, right)]
        lhs, rhs = (_comparable_cells(hit.chunk) for hit in hits)
        differences = sorted(field for field in lhs.keys() & rhs.keys() if lhs[field] != rhs[field])
        hint = f"{category}: {key}"
        if differences:
            hint += "; check differing " + ", ".join(differences[:3])
        pairs.append(EvidencePair(hint, *hits))
        if len(pairs) >= limit:
            break
    return pairs


_TECHNICAL_TERMS = (
    (r"\b(?:loads?|capacities|capacity|strength|pull[- ]?out|tension|shear|yield|torque|tensile)\b",
     r"\b(?:loads?|capacities|capacity|strength|pull[- ]?out|tension|shear|yield|torque|tensile|kn|mpa)\b"),
    (r"\b(?:size|sizes|dimensions?|range|threads?|lengths?|diameter|width|tolerances?)\b",
     r"\b(?:size|sizes|dimensions?|range|threads?|lengths?|diameter|dia|width|tolerances?|fastened thickness)\b"),
    (r"\b(?:installation|install|embedment|substrate|holes?|drill(?:ing)?|cur(?:e|ing)|concrete)\b",
     r"\b(?:installation|embedment|substrate|holes?|drill(?:ing)?|cur(?:e|ing)|bond|concrete|set time)\b"),
    (r"\b(?:grades?|property class|materials?|finish(?:es)?|coatings?|galvaniz\w*|hdg|stainless)\b",
     r"\b(?:grades?|property class|materials?|finish(?:es)?|coatings?|galvani[sz]\w*|hdg|stainless|passivat\w*)\b"),
    (r"\b(?:standards?|certifi\w*|approv\w*|compliance|test report)\b",
     r"\b(?:standards?|certifi\w*|approv\w*|compliance|test report|en 10204|iso|astm|eta)\b"),
)
_TECHNICAL_CUES = tuple((re.compile(request, re.I), re.compile(evidence, re.I))
                        for request, evidence in _TECHNICAL_TERMS)


def supplement_technical_evidence(
    records: list[DocumentRecord], question: str, existing: list[Hit], *, limit: int = 2,
) -> list[Hit]:
    """Retrieve at most two extra indexed technical passages, without remote calls."""
    targets = [pattern for requested, pattern in _TECHNICAL_CUES if requested.search(question)]
    if not targets:
        return []
    codes = identifiers(question) | set(re.findall(r"\bm\d{1,3}\b", question.casefold()))
    terms = query_terms(question)
    used = {(hit.doc_id, hit.chunk.chunk_id) for hit in existing}

    def candidates():
        for record in records:
            for chunk in record.chunks:
                if (record.doc_id, chunk.chunk_id) in used:
                    continue
                context = chunk.section_label
                rows = chunk.table_rows or []
                headings = " ".join(chunk.table_columns or [])
                # Score rows separately so a product code in one row cannot
                # promote unrelated values from a sibling row.
                for body, row in (((" ".join(row), row) for row in rows) if rows else [(chunk.text, None)]):
                    matched = sum(bool(pattern.search(f"{headings} {body}")) for pattern in targets)
                    if not matched:
                        continue
                    subject = f"{context} {body}"
                    row_codes = identifiers(subject) | set(re.findall(r"\bm\d{1,3}\b", subject.casefold())) if codes else set()
                    overlap = len(terms & query_terms(f"{context} {headings} {body}"))
                    score = (len(codes & row_codes), matched, overlap, int(row is not None))
                    yield score, record, chunk, row

    best = {}
    for score, record, chunk, row in candidates():
        key = (record.doc_id, chunk.chunk_id)
        if key not in best or score > best[key][0]:
            best[key] = (score, record, chunk, row)
    ranked = nsmallest(limit, best.values(), key=lambda item: tuple(-value for value in item[0]))
    return [Hit(row_excerpt(chunk, [row]) if row else chunk, 0.0, None, None,
                doc_id=record.doc_id, filename=record.filename)
            for _, record, chunk, row in ranked]
