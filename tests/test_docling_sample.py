"""Parse the committed sample PDFs with Docling.

Skipped automatically when Docling cannot import. Run with:

    pytest -m integration
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AGREEMENT = ROOT / "samples" / "services_agreement.pdf"
SCANNED = ROOT / "samples" / "scanned_notice.pdf"

pytestmark = pytest.mark.integration

docling = pytest.importorskip("docling")


def test_docling_lifts_the_fee_schedule_as_a_grid():
    from diw.demo_corpus import FEE_ROWS
    from diw.parsing import DoclingParser

    parsed = DoclingParser(ocr=False, max_pages=10).parse(AGREEMENT)
    blob = " ".join(block.text for block in parsed.blocks)
    for block in parsed.blocks:
        for cells in block.table_rows or []:
            blob += " " + " ".join(cells)
    folded = blob.casefold()
    assert "northwind" in folded
    assert "helios" in folded
    assert "1.5%" in blob
    assert "30 days" in folded
    assert "net 15" in folded
    tables = [block for block in parsed.blocks if block.kind == "table" and block.table_rows]
    assert tables, "Docling did not emit a structured table for the fee schedule"
    flat_rows = [tuple(cell.casefold() for cell in row) for table in tables for row in (table.table_rows or [])]
    expected = tuple(cell.casefold() for cell in FEE_ROWS[1])
    assert expected in flat_rows
    assert any(block.page >= 2 for block in parsed.blocks)
    assert not parsed.pages_failed


def test_docling_ocr_reads_the_image_only_notice():
    from diw.parsing import DoclingParser

    parsed = DoclingParser(ocr=True, max_pages=2).parse(SCANNED)
    blob = " ".join(block.text for block in parsed.blocks).casefold()
    for block in parsed.blocks:
        for row in block.table_rows or []:
            blob += " " + " ".join(row).casefold()
    assert "northwind" in blob or "helios" in blob or "renew" in blob
    assert not parsed.pages_failed
