"""Adapter behaviour without Docling weights. A stand-in document is enough."""

from pathlib import Path

import pandas as pd

from diw.parsing import blocks_from_document, inspect_pdf_pages


class _Prov:
    def __init__(self, page_no: int) -> None:
        self.page_no = page_no


class _Item:
    def __init__(self, label: str, text: str, page: int, ref: str) -> None:
        self.label = label
        self.text = text
        self.prov = [_Prov(page)]
        self.self_ref = ref


class _FrameTable:
    label = "table"
    self_ref = "#/tables/0"
    captions = []

    def __init__(self) -> None:
        self.prov = [_Prov(2)]

    def export_to_dataframe(self, doc):
        return pd.DataFrame(
            [
                {"Service": "Intake automation", "Unit": "clinic", "Monthly fee (USD)": "1200"},
                {"Service": "Document review", "Unit": "packet", "Monthly fee (USD)": "450"},
            ]
        )


class _Document:
    def __init__(self) -> None:
        self.table = _FrameTable()
        self.tables = [self.table]

    def iterate_items(self):
        return [
            (_Item("page_header", "running header", 1, "h"), 1),
            (_Item("title", "Master Services Agreement", 1, "t"), 1),
            (_Item("section_header", "3. Fees", 2, "s"), 2),
            (self.table, 2),
            (_Item("picture", "", 2, "pic"), 1),
        ]


def test_adapter_keeps_table_grid_and_skips_furniture():
    warnings: list[str] = []
    blocks, figures = blocks_from_document(_Document(), warnings)
    assert figures == 1
    assert any("Skipped 1 figure" in note for note in warnings)
    assert all(block.text != "running header" for block in blocks)
    headings = [block.text for block in blocks if block.kind == "heading"]
    assert headings == ["Master Services Agreement", "3. Fees"]
    tables = [block for block in blocks if block.kind == "table"]
    assert len(tables) == 1
    table = tables[0]
    assert table.page == 2
    assert table.table_columns == ["Service", "Unit", "Monthly fee (USD)"]
    assert table.table_rows[1] == ["Document review", "packet", "450"]
    # The same table is also listed on document.tables and must not be duplicated.
    assert len(tables) == 1


def test_maintenance_log_fast_path_defers_the_page_with_a_table():
    fixture = Path(__file__).resolve().parents[1] / "samples" / "corpus" / "helios_maintenance_log.pdf"
    fast, blank = inspect_pdf_pages(fixture, 100, fast=True)
    assert not blank
    assert set(fast) == set(range(1, 101)) - {40}
    assert any("18.6 Nm" in block.text for block in fast[97])
    assert any("No unscheduled parts" in block.text for block in fast[100])
    assert all(box["page"] == 100 for block in fast[100] for box in block.boxes)
