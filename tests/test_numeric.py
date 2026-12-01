from dataclasses import replace

import pytest

from diw.generation import _clean_fields, numeric_claim_warnings, value_support
from diw.numeric import verify_calculation
from diw.textutil import markdown_table
from diw.types import Chunk, Hit


def _table(columns, rows, section="Test data", chunk_id="c001"):
    return Chunk(chunk_id, "table", markdown_table(columns, rows), 1, 1, [section], "", columns, rows)


@pytest.mark.parametrize(("value", "quote", "status"), [
    ("0%–3.0%", "Guidance ranges from 0%-3% in constant currency", "supported"),
    ("0%–3%", "Base forecast is 0%. Stretch forecast is 3%.", "unsupported"),
    ("-10 °C to 55 °C", "Operating range is −10 C – 55 C.", "supported"),
    ("10 °C to 55 °C", "Operating range is −10 C – 55 C.", "unsupported"),
    ("±0.050 mm", "Specified tolerance is ±0.05 millimetres.", "supported"),
    ("0.050 mm", "Specified tolerance is ±0.05 mm.", "unsupported"),
    ("USD −1,234.50", "The change was -1234.5 USD.", "supported"),
    ("CAD 1,234.50", "The change was USD 1,234.50.", "unsupported"),
    ("INR 255,324 crore", "Net revenue was ₹2,55,324 crore.", "supported"),
    ("£1,200", "The amount is GBP 1 200.", "supported"),
    ("15 MPa", "Pressure was 15 bar.", "unsupported"),
    ("15 mm", "Part length was 15 mm².", "unsupported"),
    ("42 Nm", "The observed torque was 42 N·m.", "supported"),
    ("M8 to M30", "Stud size range M8-M30.", "supported"),
    ("M20", "Stud size range M8-M30.", "unsupported"),
    ("CP-100", "The extracted product code is DS-100.", "unsupported"),
])
def test_direct_values(value, quote, status):
    assert value_support("Measurement", value, quote)[0] == status


def test_table_value_must_match_quoted_row_column_period_and_unit():
    chunk = _table(
        ["Item", "FY 2026 Width (mm)", "FY 2026 Length (mm)", "FY 2025 Width (mm)"],
        [["CP-100", "12.0", "28.0", "16.0"], ["DS-240", "24.0", "32.0", "18.0"]],
    )
    quote = chunk.text.splitlines()[2]
    raw = {"name": "CP-100 width FY26", "value": "12 mm", "quote": quote, "citation_ids": ["c001"]}
    assert _clean_fields([raw], {"c001": chunk})[0][0]["grounded"]
    for name, value, excerpt in (
        (raw["name"], "28 mm", quote),
        (raw["name"], "16 mm", quote),
        (raw["name"], "24 mm", chunk.text),
        (raw["name"], "12 cm", quote),
        ("DS-240 width FY26", "12 mm", quote),
        (raw["name"], "12 mm", "CP-100"),
    ):
        fields, warnings = _clean_fields([raw | {"name": name, "value": value, "quote": excerpt}], {"c001": chunk})
        assert warnings and not fields[0]["grounded"], (name, value)
    answer = "\n".join(["| Item | FY 2026 Width |", "| --- | --- |", "| CP-100 | 12 mm [c001] |"])
    hit = Hit(chunk, 0, None, None)
    assert not numeric_claim_warnings(answer, [hit])
    assert numeric_claim_warnings(answer.replace("12 mm", "28 mm"), [hit])


def test_range_can_use_explicit_bounds_in_adjacent_cells_only():
    chunk = _table(["Part", "Minimum width (mm)", "Maximum width (mm)", "Maximum length (mm)"],
                   [["CP-100", "10", "15", "40"], ["DS-240", "9", "30", "45"]])
    quote = chunk.text.splitlines()[2]
    assert value_support("CP-100 width range", "10–15 mm", quote, [chunk])[0] == "supported"
    assert value_support("CP-100 width range", "10–40 mm", quote, [chunk])[0] == "unsupported"
    assert value_support("CP-100 width range", "10–30 mm", chunk.text, [chunk])[0] == "unsupported"


def test_same_period_reconciliation_and_cited_explicit_arithmetic():
    chunk = _table(["Measure", "FY 2026 Operating Margin (%)", "FY 2025 Operating Margin (%)"],
                   [["Reported IFRS", "20.3", "21.1"], ["Adjustment", "0.7", "0"],
                    ["Adjusted non-IFRS", "21.0", "21.1"]], "Operating margin reconciliation")
    quote = chunk.text.splitlines()
    operands = [
        {"name": "Adjusted annual operating margin FY26", "value": "21.0%", "citation_id": "c001", "quote": quote[4]},
        {"name": "Reported annual operating margin FY26", "value": "20.3%", "citation_id": "c001", "quote": quote[2]},
    ]
    spec = {"operation": "subtract", "operands": operands}
    sources = {"c001": chunk}
    name = "Operating margin difference"
    assert verify_calculation(name, "0.7 percentage points", spec, sources) == spec
    assert verify_calculation(name, "0.7%", spec, sources) is None
    assert verify_calculation(name, "0.8 percentage points", spec, sources) is None
    assert verify_calculation(name, "0.7 pp", spec | {"operands": [
        operands[0], operands[1] | {"name": "Reported annual operating margin FY25", "quote": quote[2]},
    ]}, sources) is None
    assert verify_calculation(name, "0.7 pp", spec | {"operands": [
        operands[0], operands[1] | {"citation_id": "c999"},
    ]}, sources) is None
    field, warnings = _clean_fields([{"name": name, "value": "0.7 pp", "citation_ids": ["c001"], "calculation": spec}], sources)
    assert not warnings and field[0]["support_kind"] == "calculated"
    hits = [Hit(chunk, 0, None, None)]
    assert not numeric_claim_warnings("The FY26 operating margin adjustment was 0.7 percentage points [c001].", hits)
    assert numeric_claim_warnings("The FY25 operating margin adjustment was 0.7 percentage points [c001].", hits)


def test_chat_needs_both_operands_for_a_comparison():
    left = Chunk("c001", "text", "The annual operating margin was 24.3%.", 1, 1, [], "")
    right = replace(left, chunk_id="c002", text="The annual operating margin was 21.1%.")
    answer = "The annual operating margin of 24.3% is 3.2 points above the annual operating margin of 21.1% [c001] [c002]."
    hits = [Hit(chunk, 0, None, None) for chunk in (left, right)]
    assert not numeric_claim_warnings(answer, hits)
    assert numeric_claim_warnings(answer.replace("3.2", "3.3"), hits)
    assert numeric_claim_warnings(answer.replace("[c002]", ""), hits)
    wrong_scope = replace(right, text="The quarterly operating margin was 21.1%.")
    assert numeric_claim_warnings(answer, [hits[0], Hit(wrong_scope, 0, None, None)])
