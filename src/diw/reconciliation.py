"""Compare invoice, order and contractual terms from indexed table evidence."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from decimal import Decimal, localcontext
import re
import unicodedata

from diw.types import Citation, DocumentRecord


ROLES = ("invoice", "purchase_order", "contract")
_CURRENCY = re.compile(r"\b(USD|EUR|GBP|INR|CAD|AUD|JPY|CHF)\b", re.I)
_NUMBER = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+-]?\.\d+")
_UNIT = {
    "ea": "EA", "each": "EA", "unit": "EA", "units": "EA", "piece": "EA", "pieces": "EA",
    "pc": "EA", "pcs": "EA", "kg": "KG", "kilogram": "KG", "kilograms": "KG",
    "hr": "HR", "hour": "HR", "hours": "HR", "h": "HR", "l": "L", "litre": "L",
}
_COLUMN = {
    "identifier": r"^(?:sku|item (?:code|id|no|number)|part (?:code|id|no|number)|product code|material code)$",
    "description": r"^(?:description|item description|product description|line description|product|item|service)$",
    "quantity": r"^(?:qty|quantity|(?:order(?:ed)?|billed|invoice|invoiced|max|maximum|contract) (?:qty|quantity))$",
    "unit": r"^(?:uom|unit|unit of measure)$",
    "price": r"^(?:(?:agreed|contract|catalog|billed|ordered|invoice) )?(?:unit price|unit cost|unit rate|rate|price per unit)(?:\b|$)",
    "amount": r"^(?:line amount|line total|amount|extended amount|extended price)(?:\b|$)",
    "currency": r"^(?:currency|currency code)$",
}
_REFERENCE = {
    "purchase_order": re.compile(r"(?i)\b(?:purchase order|po)(?:\s+(?:number|no\.?|reference|ref\.?))?\s*[:#]\s*([\w./-]+)"),
    "contract": re.compile(r"(?i)\b(?:contract|agreement)(?:\s+(?:number|no\.?|reference|ref\.?))?\s*[:#]\s*([\w./-]+)"),
}
_LABEL = {"invoice": "Invoice", "purchase_order": "Purchase order", "contract": "Contract"}


def _words(value: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", value).casefold()))


def _identifier(value: str) -> str:
    return "".join(character for character in unicodedata.normalize("NFKC", value).upper() if character.isalnum())


def _currency(value: str) -> str:
    aliases = {"US$": "USD", "€": "EUR", "£": "GBP", "₹": "INR", "CA$": "CAD", "AU$": "AUD"}
    found = {match.upper() for match in _CURRENCY.findall(value)}
    for token, code in aliases.items():
        if token in value.upper():
            found.add(code)
    return next(iter(found)) if len(found) == 1 else ""


def _decimal(value: str) -> Decimal | None:
    normalized = _CURRENCY.sub("", value.upper())
    for symbol in ("US$", "CA$", "AU$", "$", "€", "£", "₹"):
        normalized = normalized.replace(symbol, "")
    candidate = normalized.strip()
    if not _NUMBER.fullmatch(candidate):
        return None
    return Decimal(candidate.replace(",", ""))


@dataclass(frozen=True)
class Line:
    identifier: str
    description: str
    quantity: Decimal | None
    price: Decimal | None
    quantity_is_cap: bool
    amount: Decimal | None
    unit: str
    currency: str
    citation: Citation
    problems: tuple[str, ...]


def _lines(record: DocumentRecord) -> list[Line]:
    lines = []
    for chunk in record.chunks:
        columns = chunk.table_columns or []
        if not columns or not chunk.table_rows:
            continue
        fields = {}
        for name, pattern in _COLUMN.items():
            hits = [i for i, title in enumerate(columns) if re.search(pattern, _words(title))]
            if len(hits) == 1:
                fields[name] = hits[0]
        if not {"identifier", "description"} & fields.keys() or not {"price", "quantity"} & fields.keys():
            continue
        cite = Citation.from_chunk(chunk, doc_id=record.doc_id, filename=record.filename)
        for row in chunk.table_rows:
            def cell(key: str) -> str:
                pos = fields.get(key)
                return row[pos].strip() if pos is not None and pos < len(row) else ""

            item, description = cell("identifier"), cell("description")
            if not (item or description) or _words(item or description) in {"subtotal", "total", "tax", "grand total", "total due"}:
                continue
            quantity, price, amount = (_decimal(cell(key)) for key in ("quantity", "price", "amount"))
            raw_unit = _words(cell("unit"))
            unit = _UNIT.get(raw_unit, raw_unit.upper()) if raw_unit else ""
            price_heading = columns[fields["price"]] if "price" in fields else ""
            evidence_codes = {_currency(value) for value in (cell("currency"), cell("price"), price_heading, cell("amount"))} - {""}
            currency = next(iter(evidence_codes)) if len(evidence_codes) == 1 else ""
            problems = tuple(f"{label} has an unreadable number" for label, value in
                             (("quantity", quantity), ("price", price), ("line amount", amount)) if cell({"line amount": "amount"}.get(label, label)) and value is None)
            if len(evidence_codes) > 1:
                problems += ("currency evidence conflicts",)
            quantity_heading = _words(columns[fields["quantity"]]) if "quantity" in fields else ""
            cap = quantity_heading.startswith(("max ", "maximum "))
            lines.append(Line(item, description, quantity, price, cap, amount, unit, currency, cite, problems))
    return lines


def _reference_citations(record: DocumentRecord, kind: str) -> dict[str, Citation]:
    found = {}
    for chunk in record.chunks:
        if chunk.kind != "text":
            continue
        for reference in _REFERENCE[kind].findall(chunk.text):
            if not any(character.isdigit() for character in reference):
                continue
            found.setdefault(_identifier(reference), Citation.from_chunk(chunk, doc_id=record.doc_id, filename=record.filename))
    return found


def _reference_checks(records: dict[str, DocumentRecord]) -> list[dict]:
    checks = []
    for subject, counterpart, kind in (
        ("invoice", "purchase_order", "purchase_order"),
        ("purchase_order", "contract", "contract"),
    ):
        left = _reference_citations(records[subject], kind)
        right = _reference_citations(records[counterpart], kind)
        if len(left) > 1 or len(right) > 1:
            status = "ambiguous"
        elif not left or not right:
            status = "missing"
        else:
            status = "matched" if left.keys() == right.keys() else "mismatched"
        checks.append(dict(label=f"{_LABEL[subject]} → {_LABEL[counterpart]}", status=status,
                           values=[*left, *right], sources=[asdict(cite) for cite in (*left.values(), *right.values())]))
    return checks


def _line_checks(group: dict[str, list[Line]]) -> list[dict]:
    checks = []

    def add(field, status, reason):
        checks.append(dict(field=field, status=status, reason=reason))

    for role in ROLES:
        candidates = group.get(role, [])
        if not candidates:
            add("Line item", "missing", f"{_LABEL[role]} has no matching indexed line.")
        if len(candidates) > 1:
            add("Line item", "ambiguous", f"{_LABEL[role]} has multiple candidate lines.")
        for candidate in candidates:
            for problem in candidate.problems:
                add("Source value", "ambiguous", f"{_LABEL[role]} {problem}.")
    if any(len(group.get(role, [])) != 1 for role in ROLES):
        return checks

    bill, order, terms = (group[role][0] for role in ROLES)
    for role, line in zip(ROLES, (bill, order, terms)):
        for field in ("price", "currency", "unit"):
            if getattr(line, field) in (None, ""):
                add(field.title(), "missing", f"{_LABEL[role]} has no unambiguous {field}.")
    if not bill.unit or not order.unit or not terms.unit:
        comparable_units = False
    else:
        comparable_units = bill.unit == order.unit == terms.unit
        if not comparable_units:
            add("Unit", "mismatched", f"Units differ ({bill.unit}, {order.unit}, {terms.unit}). No unit conversion was assumed.")

    currency_known = all(line.currency for line in (bill, order, terms))
    currencies_match = currency_known and bill.currency == order.currency == terms.currency
    if currency_known and not currencies_match:
        add("Currency", "mismatched", f"Currencies differ ({bill.currency}, {order.currency}, {terms.currency}).")
    if comparable_units and currencies_match and bill.price is not None:
        for role, counterpart in (("purchase_order", order), ("contract", terms)):
            if counterpart.price is not None and bill.price != counterpart.price:
                add("Unit price", "mismatched", f"Invoice {bill.currency} {bill.price} per {bill.unit} differs from {_LABEL[role].lower()} {counterpart.price}.")
    if bill.quantity is None or order.quantity is None:
        add("Quantity", "missing", "Invoice or purchase order quantity is absent or unreadable.")
    elif comparable_units:
        if bill.quantity != order.quantity:
            add("Quantity", "mismatched", f"Invoice quantity {bill.quantity} differs from purchase order quantity {order.quantity}.")
        if terms.quantity_is_cap and terms.quantity is not None and bill.quantity > terms.quantity:
            add("Quantity", "mismatched", f"Invoice quantity {bill.quantity} exceeds the contract maximum of {terms.quantity}.")
    if bill.amount is not None and bill.quantity is not None and bill.price is not None:
        with localcontext() as context:
            context.prec = max(28, len(bill.quantity.as_tuple().digits) + len(bill.price.as_tuple().digits))
            computed = bill.quantity * bill.price
        if bill.amount != computed:
            add("Line amount", "mismatched", f"Invoice line amount {bill.amount} differs from quantity × unit price ({computed}).")
    return checks


def reconcile(records: dict[str, DocumentRecord]) -> dict:
    by_role = {role: _lines(records[role]) for role in ROLES}
    descriptions = defaultdict(set)
    for lines in by_role.values():
        for line in lines:
            if line.identifier and line.description:
                descriptions[_words(line.description)].add(_identifier(line.identifier))

    groups = defaultdict(lambda: defaultdict(list))
    uncertain = set()
    for role, lines in by_role.items():
        for line in lines:
            identifier = _identifier(line.identifier)
            description = _words(line.description)
            matches = descriptions.get(description, set())
            if identifier:
                key = identifier
            elif len(matches) == 1:
                key = next(iter(matches))
            else:
                key = "description:" + description
                if len(matches) > 1:
                    uncertain.add(key)
            groups[key][role].append(line)

    output = []
    for key, group in groups.items():
        first = next(line for role in ROLES for line in group.get(role, []))
        checks = _line_checks(group)
        if key in uncertain:
            checks.append(dict(field="Item identifier", status="ambiguous", reason="The description matches multiple item identifiers."))
        statuses = {check["status"] for check in checks}
        status = next((name for name in ("ambiguous", "mismatched", "missing") if name in statuses), "matched")
        values = {}
        sources = {}
        for role in ROLES:
            candidates = group.get(role, [])
            sources[role] = [asdict(cite) for cite in {line.citation.chunk_id: line.citation for line in candidates}.values()]
            if len(candidates) == 1:
                line = candidates[0]
                values[role] = {
                    field: str(getattr(line, field)) if getattr(line, field) is not None else None
                    for field in ("identifier", "description", "quantity", "price", "amount", "unit", "currency")
                }
                values[role]["quantity_is_cap"] = line.quantity_is_cap
        output.append(dict(item=first.identifier or (key if not key.startswith("description:") else ""),
                           description=first.description, status=status, checks=checks, values=values, sources=sources))

    return dict(
        documents={role: dict(doc_id=records[role].doc_id, filename=records[role].filename) for role in ROLES},
        references=_reference_checks(records),
        rows=output,
        warnings=[f"{_LABEL[role]} has no comparable line-item table in the index." for role in ROLES if not by_role[role]],
    )
