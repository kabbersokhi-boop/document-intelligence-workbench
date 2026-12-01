"""Classify document structure from a bounded sample of indexed or parsed text."""

from __future__ import annotations

import re
from dataclasses import dataclass

from diw.types import Chunk, ParsedBlock

CLASSIFIER_VERSION = 2
DOCUMENT_TYPES = {
    "invoice": "Invoice",
    "purchase_order": "Purchase order",
    "contract": "Contract or agreement",
    "technical_catalogue": "Technical catalogue",
    "technical": "Technical specification",
    "material_test_certificate": "Material test certificate",
    "quality_inspection_report": "Quality inspection report",
    "financial_report": "Financial report",
    "procedure": "Procedure",
    "form": "Form",
    "correspondence": "Correspondence",
    "other": "Other",
}


@dataclass(frozen=True)
class Signals:
    title: str
    cues: tuple[str, ...]


# A heading identifies a document. Line-item prices and words in boilerplate
# can corroborate its identity, but cannot supply a transactional title.
_SIGNALS = {
    "invoice": Signals(r"(?:(?:supplier|commercial|tax|sales|pro forma|vat) )?invoice",
                       (r"invoice (?:number|no\.?|date)\b", r"\bbill to\b", r"\b(?:amount|total|balance) due\b",
                        r"\bremit to\b", r"\b(?:sales tax|vat total)\b")),
    "purchase_order": Signals(r"(?:(?:official|blanket|standard) )?purchase order",
                              (r"purchase order (?:number|no\.?)\b|\bPO[- ](?:\d|no\b)", r"\border date\b",
                               r"\b(?:ordered|order) (?:qty|quantity)\b", r"\b(?:deliver|ship) to\b|\bdelivery date\b",
                               r"\bpurchase order total\b")),
    "contract": Signals(r"(?:[\w&'-]+ ){0,7}(?:agreement|contract)",
                        (r"\b(?:effective date|term of (?:this|the) agreement)\b", r"\bgoverning law\b",
                         r"\btermination (?:for|notice|of)\b", r"\bwhereas\b|\bthe parties agree\b",
                         r"\b(?:schedule [a-z] specifies|contract price|contract term)\b")),
    "technical_catalogue": Signals(r"(?:[\w&'-]+ ){0,7}(?:catalogue|catalog|product selection guide)",
                                  (r"\bproduct (?:family|families|range|groups?|variants)\b|\bproduct\s+0[1-9]\b",
                                   r"\bsize reference\b|\bdimensions? table\b", r"\b(?:grade|material|finish) (?:options|variants)\b",
                                   r"\b(?:typical applications|product features)\b", r"\btechnical data sheets?\b")),
    "technical": Signals(r"(?:[\w&'-]+ ){0,7}(?:technical report|technical (?:data sheet|specification)|specifications?)",
                         (r"\bthis specification\b", r"\b(?:tolerances?|calibration interval|calibrate every)\b", r"\boperating limits\b",
                          r"\b(?:ingress|acceptance criteria)\b", r"\bpart (?:numbers?|code)\b")),
    "material_test_certificate": Signals(
        r"(?:[\w&'-]+ ){0,5}(?:mill test (?:report|certificate)|material test (?:report|certificate)|inspection certificate)(?: en 10204(?: 3\.[12])?)?",
        (r"\b(?:heat|cast|batch) (?:number|no\.?|identification)\b", r"\bchemical (?:composition|analysis)\b",
         r"\b(?:mechanical (?:tests?|properties)|yield strength|tensile strength)\b", r"\b(?:en 10204|certificate (?:number|no\.?))\b")),
    "quality_inspection_report": Signals(
        r"(?:[\w&'-]+ ){0,6}inspection (?:report|record|register|results)",
        (r"\binspection date\b|\bdate of inspection\b", r"\bmeasured (?:values?|dimensions?|outlet pressure)\b",
         r"\b(?:nonconformit\w*|non-conformit\w*|out of tolerance)\b", r"\binspection (?:result|status)\b|\bpassed the .*? test\b",
         r"\b(?:specified tolerance|acceptance criteria)\b")),
    "financial_report": Signals(
        r"(?:[\w&'-]+ ){0,7}(?:financial (?:report|results|statements)|statement of (?:cash flows|comprehensive income))",
        (r"\b(?:revenue|revenues|turnover)\b", r"\b(?:operating margin|net profit|cash flow)\b",
         r"\b(?:ifrs|ind[ -]as|balance sheet)\b", r"\b(?:fy ?\d{2,4}|(?:quarter|year) ended)\b")),
    "procedure": Signals(r"(?:[\w&'-]+ ){0,7}(?:runbook|procedure|standard operating procedure)",
                         (r"\bfirst.response\b", r"\b(?:escalation|on-call)\b", r"\bresolution target\b",
                          r"\bmaintenance window\b")),
    "form": Signals(r"(?:[\w&'-]+ ){0,7}(?:form|field sheet)",
                    (r"\bplease complete\b", r"\bdate of birth\b", r"\bcheckbox\b",
                     r"\b(?:print name|sign here|required fields)\b")),
    "correspondence": Signals(r"(?:[\w&'-]+ ){0,7}(?:letter|memorandum|correspondence)",
                              (r"(?m)^\s*(?:dear\s|to whom it may concern)", r"(?m)^\s*(?:sincerely|(?:kind |best )?regards)\b",
                               r"(?m)^\s*subject\s*:", r"(?m)^\s*(?:from|recipient|to)\s*:")),
}
_COVER_REFERENCE = re.compile(r"\b(?:no|number|date|copy|reference|total)\s*:|\b(?:related|attached|see|according to)\b")


def classify_blocks(blocks: list[ParsedBlock]) -> tuple[str, str]:
    return _classify((block.page, block.kind == "heading", block.text, block.table_columns) for block in blocks[:80])


def classify_chunks(chunks: list[Chunk]) -> tuple[str, str]:
    """Use stored section paths, cover lines and grids for older manifests."""
    sample = []
    seen = set()
    for chunk in chunks[:80]:
        for heading in chunk.section_path:
            if heading not in seen:
                sample.append((chunk.page_start, True, heading, None))
                seen.add(heading)
        sample.append((chunk.page_start, False, chunk.text, chunk.table_columns))
    return _classify(sample)


def _classify(parts) -> tuple[str, str]:
    body = []
    cover = []
    headers = []
    for page, heading, text, columns in parts:
        if page > 4:
            continue
        body.append(text.casefold()[:1600])
        if columns:
            headers.extend(columns)
        if page <= 4 and not columns:
            lines = [line.strip().casefold() for line in text.splitlines() if line.strip()]
            for line in lines if heading else list(dict.fromkeys(lines[:4] + lines[-2:])):
                # PDF covers often combine a company name and the document title.
                for title in re.split(r"\s+[|·:]\s+", line):
                    title = re.sub(r"\s+\d{1,4}$", "", title.strip(" .–—"))
                    if len(title) <= 88 and not _COVER_REFERENCE.search(title) and (page <= 2 or re.search(r"catalogue|catalog|product selection guide", title)):
                        cover.append((page, title))
    if not any(body):
        return "other", "No extractable text to classify."

    sample = "\n".join(body + [" | ".join(headers).casefold()])
    matches = {}
    for label, signals in _SIGNALS.items():
        title = next(((page, line) for page, line in cover if re.fullmatch(signals.title, line)), (0, ""))
        cues = [match.group() for cue in signals.cues if (match := re.search(cue, sample))]
        matches[label] = (title, cues)

    # A catalogue can use a generic “Specification” subsection. Prefer a full
    # catalogue identity or repeated product blocks over that generic heading.
    catalogue_title, catalogue_cues = matches["technical_catalogue"]
    if not catalogue_title[1] and len(catalogue_cues) >= 2 and len(set(re.findall(r"\bproduct\s+0[1-9]\b", sample))) >= 2:
        matches["technical_catalogue"] = ((4, "numbered product families"), catalogue_cues)
    if matches["technical_catalogue"][0][1] and matches["technical"][0][1] == "specification":
        matches["technical"] = ((0, ""), matches["technical"][1])

    earliest = min((page for (page, title), _ in matches.values() if title and title != "specification"), default=0)
    titled = [(label, title, cues) for label, ((page, title), cues) in matches.items()
              if page == earliest and title and title != "specification"]
    if len(titled) == 1:
        label, title, _ = titled[0]
        return label, f"Document heading: {title}."
    if len(titled) > 1:
        ranked = sorted(titled, key=lambda entry: len(entry[2]), reverse=True)
        label, title, cues = ranked[0]
        if len(cues) >= len(ranked[1][2]) + 2:
            return label, f"Document heading: {title}. Corroborated by {', '.join(cues)}."
        return "other", "Conflicting document headings. The document type is ambiguous."

    title, cues = matches["technical"]
    if title[1] == "specification" and len(cues) >= 2 and all(len(other[1]) < len(cues)
                                                            for key, other in matches.items() if key != "technical"):
        return "technical", f"Specification heading corroborated by {', '.join(cues)}."

    strong = {"invoice": 3, "purchase_order": 4, "contract": 3, "technical_catalogue": 4,
              "technical": 3, "material_test_certificate": 3, "quality_inspection_report": 4,
              "financial_report": 4, "procedure": 3, "form": 3, "correspondence": 2}
    ranked = sorted(matches.items(), key=lambda entry: len(entry[1][1]), reverse=True)
    label, (_, cues) = ranked[0]
    if len(cues) >= strong[label] and len(cues) > len(ranked[1][1][1]):
        return label, f"Corroborating evidence: {', '.join(cues)}."
    return "other", "The sample does not establish a single document type."
