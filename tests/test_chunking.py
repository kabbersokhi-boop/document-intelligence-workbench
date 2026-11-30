from diw.chunking import chunk_blocks
from diw.demo_corpus import FEE_COLUMNS, FEE_ROWS, agreement_blocks
from diw.types import ParsedBlock


def test_agreement_chunks_keep_the_fee_table_and_sections():
    chunks = chunk_blocks(agreement_blocks())
    tables = [chunk for chunk in chunks if chunk.kind == "table"]
    assert len(tables) == 1
    table = tables[0]
    assert table.table_columns == FEE_COLUMNS
    assert table.table_rows == FEE_ROWS
    assert table.page_start == 2
    assert "3. Fees" in table.section_label
    assert "Document review" in table.text
    assert table.table_part is None

    parties = next(chunk for chunk in chunks if "Northwind" in chunk.text)
    assert parties.page_start == 1
    assert parties.kind == "text"
    assert "1. Parties" in parties.section_label

    payment = next(chunk for chunk in chunks if "1.5%" in chunk.text)
    assert payment.page_start == 2
    assert "4. Payment" in payment.section_label

    ids = [chunk.chunk_id for chunk in chunks]
    assert ids == [f"c{i:03d}" for i in range(len(chunks))]
    assert len(set(ids)) == len(ids)


def test_large_tables_split_on_rows_and_repeat_the_header():
    rows = [[f"service {i}", "unit", "x" * 80] for i in range(30)]
    blocks = [
        ParsedBlock("heading", "Schedule", page=4, level=1),
        ParsedBlock(
            "table",
            "Rates",
            page=4,
            table_columns=["Service", "Unit", "Note"],
            table_rows=rows,
        ),
    ]
    chunks = chunk_blocks(blocks, table_chars=500)
    assert len(chunks) > 1
    assert all(chunk.kind == "table" for chunk in chunks)
    seen = []
    for chunk in chunks:
        assert chunk.table_columns == ["Service", "Unit", "Note"]
        assert "| Service | Unit | Note |" in chunk.text
        assert chunk.page_start == 4
        assert "Schedule" in chunk.section_label
        seen.extend(chunk.table_rows or [])
    assert seen == rows


def test_page_bounded_chunks_cite_only_their_source_page():
    chunks = chunk_blocks([
        ParsedBlock("text", "Earlier pages omit the closure code.", page=3),
        ParsedBlock("text", "Closure code ZZ-1009 confirms final inspection.", page=4),
    ], page_boundaries=True)
    assert [(chunk.page_start, chunk.page_end) for chunk in chunks] == [(3, 3), (4, 4)]
    assert "ZZ-1009" in chunks[1].text
