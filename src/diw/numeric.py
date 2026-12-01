"""Conservative numeric checks over the cited text and its parsed table grid."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from decimal import Decimal

from diw.textutil import collapse, markdown_table, quote_in_text
from diw.types import Chunk

_CURRENCY = r"USD|EUR|GBP|INR|CAD|AUD|JPY|CNY|\$|€|£|₹|¥"
_SCALE = r"thousand|million|billion|crores?|lakhs?|mn|bn|[BK]"
_UNIT = (
    r"percentage[- ]points?|points?|p\.p\.|pp|percent(?:age)?|%|"
    r"millimet(?:re|er)s?|centimet(?:re|er)s?|met(?:re|er)s?|mm(?:²|2)?|cm(?:²|2)?|m²|m2|m|"
    r"inches|inch|in\.|ft|µm|μm|um|kg|mg|g|lbs?|"
    r"MPa|GPa|kPa|Pa|kN|N[· ]?m|N|psi|bar|"
    r"°\s?[CF]|[CF]|°|rpm|l/min|m³/h|ml|lit(?:re|er)s?|L|"
    r"hours?|hrs?|days?|minutes?|mins?|seconds?|secs?|pieces?|pcs|each|EA"
)
_ALIAS = {
    "€": "eur", "£": "gbp", "₹": "inr", "¥": "¥",
    "mn": "million", "bn": "billion", "b": "billion", "k": "thousand",
    "percent": "%", "percentage": "%", "point": "pp", "points": "pp", "p.p.": "pp",
    "hr": "hour", "hrs": "hour", "min": "minute", "mins": "minute", "sec": "second", "secs": "second",
    "inch": "in", "in.": "in", "inches": "in", "°c": "c", "°f": "f",
    "μm": "µm", "um": "µm", "mm²": "mm2", "cm²": "cm2", "m²": "m2",
    "millimetre": "mm", "millimeter": "mm", "centimetre": "cm", "centimeter": "cm",
    "metre": "m", "meter": "m", "litre": "l", "liter": "l", "n·m": "torque", "n m": "torque",
    "pc": "ea", "pcs": "ea", "piece": "ea", "each": "ea",
}
_PLURALS = {"crore", "lakh", "hour", "day", "minute", "second", "piece", "lb",
            "millimetre", "millimeter", "centimetre", "centimeter", "metre", "meter", "litre", "liter"}
_NUMBER = r"(?:\d{1,3}(?:,\d{2})+,\d{3}|\d{1,3}(?:,\d{3})+|\d{1,3}(?:[\u00a0\u202f ]\d{3})+|\d+)(?:\.\d+)?|\.\d+"

# A range is parsed before a scalar so its hyphen cannot become the sign
# of the upper endpoint. Parentheses preserve accounting negatives.
def _endpoint(label: str) -> str:
    return (
        rf"(?P<{label}paren>\(\s*)?(?:(?P<{label}sign>[+\-±])\s*)?"
        rf"(?:(?P<{label}currency>{_CURRENCY}|M)\s*(?P<{label}inner>[+\-±])?)?"
        rf"(?P<{label}num>{_NUMBER})"
        rf"(?:\s*(?P<{label}scale>{_SCALE})(?!\w))?"
        rf"(?:\s*(?P<{label}unit>{_UNIT}|{_CURRENCY})(?!\w))?"
        rf"(?({label}paren)\s*\))"
    )


_MEASURE = re.compile(
    rf"(?<![\w./,+±\-])(?P<between>\bbetween\s+)?{_endpoint('a')}"
    rf"(?:\s*(?P<join>[-–—]|\bto\b|(?(between)\band\b|(?!)))\s*{_endpoint('b')})?"
    r"(?![\d]|[.,]\d|[/-][\w])",
    re.I,
)
_PERIOD = re.compile(r"\b(?:fy|fiscal(?: year)?)\s*['’]?(\d{2}|20\d{2})\b|\b(20\d{2})\b", re.I)
_QUARTER = re.compile(r"\bq([1-4])\b", re.I)
_METRICS = {
    "margin": r"\b(?:operating |profit |adjusted |reported )?margins?\b",
    "profit": r"\b(?:operating|net|gross) profit\b",
    "revenue": r"\b(?:revenues?|turnover)\b",
    "cash flow": r"\b(?:free cash flow|fcf)\b",
    "deal value": r"\b(?:tcv|contract value|deal value|order book)\b",
    "quantity": r"\b(?:qty|quantit(?:y|ies)|units ordered)\b",
    "price": r"\b(?:unit (?:price|cost)|price per unit)\b",
    "amount": r"\b(?:line amount|total due|line total)\b",
    "thickness": r"\bthickness\b",
    "width": r"\bwidth\b",
    "length": r"\b(?:length|lengths)\b",
    "height": r"\bheight\b",
    "tolerance": r"\btolerances?\b",
    "diameter": r"\b(?:diameter|dia)\b",
    "pressure": r"\bpressure\b",
    "torque": r"\btorque\b",
    "load": r"\b(?:capacity|loads?|pull[- ]out|shear|tension)\b",
    "strength": r"\b(?:yield|tensile) strength\b",
    "elongation": r"\belongation\b",
}
_SCOPE = re.compile(r"\b(?:reported|adjusted|maximum|minimum|target|actual|guidance|tensile|yield|inlet|outlet|yoy|qoq)\b")
_WORD = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", re.I)
_GENERIC = set("a an and at by for from in is of on or per the to was were value result field item metric data "
               "total amount measurement measured figure figures number fiscal year ended quarter period "
               "annual quarterly fy current prior month months maximum minimum".split()) | set(_ALIAS)
_DERIVED = re.compile(r"\b(?:difference|gap|delta|(?:points?|pp)\s+(?:above|below|higher|lower)|"
                      r"(?:above|below|higher|lower)\s+by)\b", re.I)
_SEPARATOR = re.compile(r"(?<=[.!?;])\s+(?!\[[cs]\d)|\s*\|\s*")
_SIGN = str.maketrans({"−": "-", "﹣": "-", "＋": "+"})


@dataclass(frozen=True)
class Measure:
    values: tuple[Decimal, ...]
    units: tuple[str, ...]
    scales: tuple[str, ...]
    qualifier: str
    raw: str
    start: int
    end: int


def _unit(token: str) -> str:
    value = collapse(token).casefold()
    if re.fullmatch(r"percentage[- ]points?", value):
        return "pp"
    value = value.replace("° ", "°")
    if value.endswith("s") and value[:-1] in _PLURALS:
        value = value[:-1]
    if token == "Nm":
        return "torque"
    return _ALIAS.get(value, value)


def _endpoint_value(match: re.Match[str], label: str, accounting: bool) -> tuple[Decimal, str, str, str]:
    number = Decimal(re.sub(r"[,\s]", "", match[label + "num"]))
    sign = match[label + "sign"] or match[label + "inner"] or ""
    if sign == "-" or (accounting and match[label + "paren"]):
        number = -number
    prefix = match[label + "currency"] or ""
    suffix = match[label + "unit"] or ""
    if prefix.casefold() == "m":
        prefix = "metric thread"
    unit = _unit(prefix) or _unit(suffix)
    if prefix and suffix and _unit(prefix) != _unit(suffix):
        unit += "/" + _unit(suffix)
    return number, unit, _unit(match[label + "scale"] or ""), "±" if sign == "±" else ""


def normalized(text: str) -> str:
    return re.sub(r"\*{1,2}|(?<!\w)[_`]|[_`](?!\w)", "", text).translate(_SIGN)


def measures(text: str, *, accounting: bool = True) -> list[Measure]:
    out = []
    for match in _MEASURE.finditer(normalized(text)):
        first = _endpoint_value(match, "a", accounting)
        if not match["bnum"]:
            out.append(Measure((first[0],), (first[1],), (first[2],), first[3], match.group(),
                               match.start(), match.end()))
            continue
        second = _endpoint_value(match, "b", accounting)
        units = (first[1] or second[1], second[1] or first[1])
        scales = (first[2] or second[2], second[2] or first[2])
        out.append(Measure((first[0], second[0]), units, scales, first[3] or second[3],
                           match.group(), match.start(), match.end()))
    return out


def _periods(text: str) -> set[int]:
    results = set()
    for fiscal, calendar in _PERIOD.findall(text):
        year = int(fiscal or calendar)
        results.add(year + 2000 if year < 100 else year)
    return results


def _frequencies(text: str) -> set[str]:
    values = set()
    if re.search(r"\b(?:annual|full[- ]year|(?:fiscal )?year ended|fy\s*\d{2,4})\b", text, re.I):
        values.add("annual")
    if _QUARTER.search(text) or re.search(r"\b(?:quarterly|quarter ended|(?:3|three) months ended)\b", text, re.I):
        values.add("quarterly")
    return values


def _metrics(text: str) -> set[str]:
    return {key for key, pattern in _METRICS.items() if re.search(pattern, text, re.I)}


def _scopes(text: str) -> set[str]:
    return set(_SCOPE.findall(text.casefold()))


def _scope_matches(name: str, row: str, column: str = "", section: str = "", *, table: bool = False) -> bool:
    name = name.replace("_", " ")
    local = f"{row} {column}"
    labels = f"{local} {section}"
    for qualifier in (_periods, _frequencies, lambda text: set(_QUARTER.findall(text.casefold()))):
        requested = qualifier(name)
        found = qualifier(column) or qualifier(row) or qualifier(section)
        if requested and (found or table) and not requested <= found:
            return False
    expected = _scopes(name)
    visited = _scopes(local if table else row or section)
    for group in ({"reported", "adjusted"}, {"minimum", "maximum"}, {"target", "actual", "guidance"},
                  {"tensile", "yield"}, {"inlet", "outlet"}, {"yoy", "qoq"}):
        terms = group & expected
        if len(terms) == 1 and (group & visited or table) and not terms <= visited:
            return False
    metric = _metrics(name)
    seen = (_metrics(column) or _metrics(row)) if table else _metrics(row)
    if metric and seen and metric.isdisjoint(seen):
        return False
    if table:
        # Labels in the section may provide the shared metric (e.g. tolerance
        # in a tolerance table). A cell in another named column cannot borrow it.
        query_words = set(_WORD.findall(name.casefold())) - _GENERIC
        label_words = set(_WORD.findall(labels.casefold())) - _GENERIC
        if query_words and not (query_words & label_words or metric & seen):
            return False
    # An explicit item identifier must belong to the cited row or clause,
    # or to the enclosing product section.
    identifiers = re.findall(r"\b(?=[a-z0-9-]*\d)[a-z][a-z0-9]*-\d+[a-z0-9-]*\b", name, re.I)
    if any(not re.search(rf"(?<![\w-]){re.escape(code)}(?![\w-])", labels, re.I) for code in identifiers):
        return False
    return True


def _unit_in_label(label: str) -> str:
    if re.search(r"%|\bpercent\b", label, re.I):
        return "%"
    match = re.search(rf"\b(?:in |unit[s]?[: ]+)?(?:\(\s*)?({_CURRENCY})\b|[€£₹¥$]", label, re.I)
    if match:
        return _unit(match.group(1) or match.group())
    match = re.search(rf"\(\s*({_UNIT})\s*\)|\b(?:in|units?)\s+({_UNIT})(?!\w)", label, re.I)
    return _unit(match.group(1) or match.group(2)) if match else ""


def _scale_in_label(label: str) -> str:
    match = re.search(rf"(?:in|million|billion|crore|lakh|\$|€|£|₹|\b(?:USD|INR|EUR|GBP)\b)\s*({_SCALE})\b", label, re.I)
    return _unit(match.group(1)) if match else ""


def _with_label(measure: Measure, label: str) -> Measure:
    unit = _unit_in_label(label)
    scale = _scale_in_label(label) if unit in {"$", "usd", "eur", "inr", "gbp", "cad", "aud", ""} else ""
    return replace(measure, units=tuple(value or unit for value in measure.units),
                   scales=tuple(value or scale for value in measure.scales))


def _unit_matches(wanted: str, found: str) -> bool:
    if not wanted or wanted == found:
        return True
    # Unqualified $ can be stated from an explicitly dollar-denominated source.
    # An ambiguous $ source cannot verify a specific currency code.
    return wanted == "$" and found in {"usd", "cad", "aud"}


def matches(wanted: Measure, evidence: Measure, *, endpoint: int | None = None) -> bool:
    if wanted.qualifier != evidence.qualifier:
        return False
    if wanted.values == evidence.values:
        return all(_unit_matches(a, b) and (not a_scale or a_scale == b_scale)
                   for a, b, a_scale, b_scale in zip(wanted.units, evidence.units, wanted.scales, evidence.scales, strict=True))
    if endpoint is not None and len(wanted.values) == 1 and len(evidence.values) == 2:
        return (wanted.values[0] == evidence.values[endpoint]
                and _unit_matches(wanted.units[0], evidence.units[endpoint])
                and (not wanted.scales[0] or wanted.scales[0] == evidence.scales[endpoint]))
    return False


def _row_cells(chunk: Chunk, quote: str | None = None):
    columns = chunk.table_columns or []
    for row in chunk.table_rows or []:
        if quote and not quote_in_text(quote, markdown_table(columns, [row])):
            # A quote may contain several complete rows. Use only cells from
            # each row that is actually quoted, never from its siblings.
            cells = {offset for offset, cell in enumerate(row) if cell.strip() and
                     re.search(rf"(?:^|\|)\s*{re.escape(collapse(cell))}\s*(?=\||$)",
                               collapse(quote), re.I)}
            if not cells or not any(offset in cells and not measures(row[offset]) for offset in cells):
                continue
        else:
            cells = set(range(len(row)))
        yield row, [(column, row[offset], offset) for offset, column in enumerate(columns)
                    if offset in cells and offset < len(row)]


def table_support(wanted: list[Measure], name: str, chunk: Chunk, quote: str | None = None) -> bool:
    """Check the column and one row together, including explicitly paired bounds."""
    section = chunk.section_label
    for row, cells in _row_cells(chunk, quote):
        # Descriptor cells identify this row. Numeric data from other columns
        # never supplies a unit, a reporting period, or a metric to a cell.
        row_label = " ".join(cell for cell in row if not measures(cell))
        if row and re.search(r"[A-Za-z]", row[0]):
            row_label = row[0] + " " + row_label
        bound_cells = {}
        candidates = []
        for column, cell, _ in cells:
            if not _scope_matches(name, row_label, column, section, table=True):
                continue
            label = column if _unit_in_label(column) else f"{column} {row_label}"
            if not _unit_in_label(label) and re.search(r"\bin\s+[$€£₹]|\bin\s+(?:USD|INR|EUR|GBP)\b", section, re.I):
                label = section
            elif not _scale_in_label(label):
                label = f"{label} {section}"
            evidence = [_with_label(value, label) for value in measures(cell)]
            if not evidence:
                continue
            candidates.extend(evidence)
            bound = re.search(r"\b(min(?:imum)?|max(?:imum)?)\b", column, re.I)
            if bound and len(evidence) == 1 and len(evidence[0].values) == 1:
                group = collapse((column[:bound.start()] + column[bound.end():]).casefold())
                pair = bound_cells.setdefault(group, {})
                pair.setdefault(bound.group()[:3].casefold(), []).append(evidence[0])
        for pair in bound_cells.values():
            low, high = pair.get("min", []), pair.get("max", [])
            if len(low) == len(high) == 1 and low[0].values <= high[0].values:
                first, last = low[0], high[0]
                if first.units == last.units and first.scales == last.scales:
                    candidates.append(replace(first, values=first.values + last.values, units=first.units + last.units,
                                              scales=first.scales + last.scales))
        if candidates and all(any(matches(value, item) for item in candidates) for value in wanted):
            return True
    return False


def prose_support(wanted: Measure, name: str, text: str, section: str = "", *, endpoint: int | None = None) -> bool:
    for line in text.splitlines():
        for clause in _SEPARATOR.split(line):
            # A prose excerpt may have a general heading and two nearby
            # numbers with different scopes. Check the label nearest each one.
            clause = normalized(clause)
            values = measures(clause, accounting=False)
            for position, item in enumerate(values):
                if not matches(wanted, item, endpoint=endpoint):
                    continue
                local = _local_label(clause, values, position) if len(values) > 1 else clause
                if _scope_matches(name, local, section=section):
                    return True
    return False


def difference(result: Measure, left: Measure, right: Measure, *, absolute: bool = False) -> bool:
    """Verify the signed difference, or an explicitly stated absolute gap."""
    if any(len(item.values) != 1 or item.qualifier for item in (result, left, right)):
        return False
    if left.units != right.units or left.scales != right.scales:
        return False
    unit = ("pp",) if left.units == ("%",) else left.units
    if result.units != unit or result.scales != left.scales:
        return False
    expected = left.values[0] - right.values[0]
    return result.values[0] == (abs(expected) if absolute else expected)


def has_difference_label(text: str) -> bool:
    return bool(_DERIVED.search(text))


def cited_support(wanted: Measure, name: str, chunk: Chunk, *, quote: str | None = None) -> bool:
    if chunk.table_rows and chunk.table_columns:
        return table_support([wanted], name, chunk, quote)
    bounds = re.search(r"\b(upper|lower|cap|ceiling|floor|top|bottom|maximum|minimum|above|below)\b", name, re.I)
    endpoint = None if not bounds else int(bounds[0].casefold() in {"upper", "cap", "ceiling", "top", "maximum", "above"})
    return prose_support(wanted, name, quote if quote is not None else chunk.text,
                         chunk.section_label, endpoint=endpoint)


def _local_label(text: str, values: list[Measure], position: int) -> str:
    """Associate a value with nearby prose without importing another value's label."""
    item = values[position]
    start = values[position - 1].end if position else 0
    end = values[position + 1].start if position + 1 < len(values) else len(text)
    before = text[max(start, item.start - 85):item.start]
    after = text[item.end:min(end, item.end + 50)]
    # A following comparison/conjunction tends to introduce the next value.
    after = re.split(r"[,;—]|\b(?:and|versus|vs\.?|with|whereas|against)\b", after, 1, flags=re.I)[0]
    before = re.split(r"[;—]|\b(?:and|versus|vs\.?|whereas|against)\b", before, flags=re.I)[-1]
    return f"{before} {after}".strip()


def derived_in_claim(result: Measure, index: int, line: str, values: list[Measure], supported: list[bool]) -> bool:
    """Check an explicit difference between the two operands stated in this claim."""
    if len(result.values) != 1 or not has_difference_label(line):
        return False
    percentage_points = result.units == ("pp",)
    expected_units = ("%",) if percentage_points else result.units
    operands = [(position, item) for position, item in enumerate(values)
                if position != index and len(item.values) == 1 and item.units == expected_units
                and item.scales == result.scales]
    if len(operands) != 2 or not all(supported[position] for position, _ in operands):
        return False
    (left_index, left), (right_index, right) = operands
    first, second = _local_label(line, values, left_index), _local_label(line, values, right_index)
    left_metric, right_metric = _metrics(first), _metrics(second)
    if not (left_metric or right_metric) or (left_metric and right_metric and not left_metric & right_metric) or (
        _frequencies(first) and _frequencies(second) and not _frequencies(first) & _frequencies(second)
    ):
        return False
    direction = re.search(r"\b(above|below|higher|lower)\b", line, re.I)
    if direction and left.end <= result.start < right.start:
        if direction.group().lower() in {"below", "lower"}:
            left, right = right, left
        return difference(result, left, right)
    return difference(result, left, right, absolute=bool(re.search(r"\b(?:gap|difference)\b", line, re.I)))


def supported_claim_values(text: str, chunks: list[Chunk], *, label: str = "") -> list[tuple[Measure, bool]]:
    """Verify one cited sentence or cell before attempting a derived comparison."""
    text = normalized(text)
    values = measures(text, accounting=False)
    checks = []
    for position, value in enumerate(values):
        local = _local_label(text, values, position)
        scope = f"{label} {local}"
        if len(values) == 1:
            scope = f"{label} {text}"
        # Preserve row and column relationships for markdown answers. In prose,
        # prefer the clause that identifies this particular value.
        derived_value = value.units == ("pp",) or (
            len(values) >= 3 and has_difference_label(local) and len(value.values) == 1
        )
        checks.append(not derived_value and any(cited_support(value, scope, chunk) for chunk in chunks))
    return [(value, checks[index] or derived_in_claim(value, index, text, values, checks)
             or any(_reconciled_percentage_points(value, f"{label} {text}", chunk) for chunk in chunks))
            for index, value in enumerate(values)]


def _reconciled_percentage_points(value: Measure, claim: str, chunk: Chunk) -> bool:
    if value.units != ("pp",) or "margin" not in _metrics(claim) or "reconciliation" not in chunk.section_label.casefold():
        return False
    rows = {}
    for row in chunk.table_rows or []:
        tag = re.match(r"reported\b|adjusted\b|adjustments?\b", row[0].casefold()) if row else None
        if tag:
            rows.setdefault(tag.group().rstrip("s"), []).append(row)
    if not all(len(rows.get(key, [])) == 1 for key in ("reported", "adjusted", "adjustment")):
        return False
    periods = _periods(claim)
    possible = 0
    for offset, header in enumerate(chunk.table_columns or []):
        if "margin" not in _metrics(header) or _unit_in_label(header) != "%" or (periods and not periods <= _periods(header)):
            continue
        if not all(offset < len(group[0]) for group in rows.values()):
            continue
        cells = [measures(rows[key][0][offset]) for key in ("reported", "adjusted", "adjustment")]
        if any(len(cell) != 1 for cell in cells):
            continue
        reported, adjusted, adjustment = (_with_label(cell[0], header) for cell in cells)
        if adjustment.values == value.values and difference(value, adjusted, reported):
            possible += 1
    return possible == 1


def verify_calculation(name: str, value: str, spec: object, sources: dict[str, Chunk]) -> dict | None:
    """Validate an explicitly cited subtraction or absolute difference."""
    if not isinstance(spec, dict) or spec.get("operation") not in ("subtract", "absolute_difference"):
        return None
    operands = spec.get("operands")
    results = measures(value)
    if not isinstance(operands, list) or len(operands) != 2 or len(results) != 1:
        return None
    verified = []
    parsed = []
    for operand in operands:
        if not isinstance(operand, dict):
            return None
        label, stated, quote, cite_id = (operand.get(key) for key in ("name", "value", "quote", "citation_id"))
        if not all(isinstance(item, str) and item.strip() for item in (label, stated, quote, cite_id)):
            return None
        chunk = sources.get(cite_id)
        numbers = measures(stated)
        if not chunk or len(numbers) != 1 or not quote_in_text(quote, chunk.text):
            return None
        if not any(item.values == numbers[0].values for item in measures(quote)) or not cited_support(numbers[0], label, chunk, quote=quote):
            return None
        parsed.append(numbers[0])
        verified.append({"name": label, "value": stated, "quote": quote, "citation_id": cite_id})
    first, second = (operand["name"] for operand in verified)
    metric = _metrics(name)
    # Both operands must denote the same recognizable metric, or share a
    # non-generic label. Matching two compatible numbers alone is insufficient.
    common = _metrics(first) & _metrics(second)
    words = [set(_WORD.findall(label.casefold())) - _GENERIC - _scopes(label) for label in (name, first, second)]
    if (metric and not metric & common) or (not common and not set.intersection(*words)):
        return None
    if _frequencies(first) and _frequencies(second) and not _frequencies(first) & _frequencies(second):
        return None
    if difference(results[0], *parsed, absolute=spec["operation"] == "absolute_difference"):
        return {"operation": spec["operation"], "operands": verified}
    return None
