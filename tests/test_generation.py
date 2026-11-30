import json

from diw.chunking import chunk_blocks
from diw.demo_corpus import agreement_blocks
from diw.generation import (
    GroundedGenerator,
    model_unavailable,
    numeric_claim_warnings,
    pack_chunks,
    parse_json_object,
    resolve_citations,
    safe_error,
    tables_from_chunks,
    uncited_sentences,
    value_support,
)
from diw.types import Chunk, Hit


class FakeLLM:
    last_model = "fake-model"

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls = []

    def complete(self, messages, **kwargs):
        self.calls.append(kwargs)
        return self.replies.pop(0)


def _hits(chunks):
    return [Hit(chunk, 1.0, 1, 1) for chunk in chunks]


def test_unknown_citations_are_removed_and_known_ones_resolve():
    chunks = chunk_blocks(agreement_blocks())
    table = next(chunk for chunk in chunks if chunk.kind == "table")
    answer = f"Document review costs 450. [{table.chunk_id}] The model also cites [c999]."
    text, citations, unknown = resolve_citations(answer, _hits([table]))
    assert "c999" not in text
    assert unknown == ["c999"]
    assert [item.chunk_id for item in citations] == [table.chunk_id]
    assert citations[0].page_start == 2
    assert citations[0].kind == "table"
    assert citations[0].table_rows[1][2] == "450"


def test_uncited_sentences_are_flagged():
    missing = uncited_sentences("The late fee is 1.5% per month [c003]. This extra claim is not supported by anything.")
    assert len(missing) == 1
    assert "extra claim" in missing[0]
    assert uncited_sentences("The document does not state this.") == []


def test_extract_uses_parser_tables_and_checks_quotes():
    chunks = chunk_blocks(agreement_blocks())
    table = next(chunk for chunk in chunks if chunk.kind == "table")
    payload = {
        "summary": f"Document review is 450 USD per packet [{table.chunk_id}].",
        "fields": [
            {
                "name": "Document review fee",
                "value": "450",
                "citation_ids": [table.chunk_id, "c999"],
                "quote": "Document review",
            },
            {
                "name": "Invented discount",
                "value": "90",
                "citation_ids": ["c999"],
                "quote": "not present in the source",
            },
        ],
        "tables": [{"rows": [["this should be ignored"]]}],
    }
    llm = FakeLLM([json.dumps(payload)])
    result = GroundedGenerator(llm).extract(
        chunks,
        "Extract the fees",
        filename="services_agreement.pdf",
        hits=_hits(chunks),
    )
    assert result.tables == tables_from_chunks(chunks)
    assert result.tables[0]["rows"][1] == ["Document review", "packet", "450"]
    assert result.tables[0]["rows"] != [["this should be ignored"]]
    fee = result.fields[0]
    assert fee["citation_ids"] == [table.chunk_id]
    assert fee["quote_verified"] is True
    # The quote "Document review" does not contain 450, so the value is not accepted.
    assert fee["support_status"] == "unsupported"
    assert fee["grounded"] is False
    invented = result.fields[1]
    assert invented["citation_ids"] == []
    assert invented["grounded"] is False
    assert any("Invented discount" in warning for warning in result.warnings)


def test_json_fence_and_error_redaction():
    assert parse_json_object('```json\n{"summary": "ok"}\n```')["summary"] == "ok"
    message = safe_error(RuntimeError("bad key gsk_ABCDEF123456 and Bearer secret-token"))
    assert "gsk_ABCDEF" not in message
    assert "secret-token" not in message
    assert model_unavailable(RuntimeError("The model llama-3.3-70b-versatile has been decommissioned"))


def test_pack_keeps_a_late_table_inside_a_tight_budget():
    chunks = chunk_blocks(agreement_blocks())
    packed, truncated = pack_chunks(chunks, max_chars=800, prefer_tables=True)
    assert truncated
    assert any(chunk.kind == "table" for chunk in packed)
    assert packed == sorted(packed, key=lambda chunk: chunk.chunk_id)



def test_numeric_claims_check_decimal_values_with_adjacent_units():
    chunk = Chunk("c001", "text", "The HS-440 tolerance is 0.05 mm.", 1, 1, [], "")
    assert numeric_claim_warnings("HS-440 has a tolerance of 0.05mm [c001].", _hits([chunk])) == []
    warnings = numeric_claim_warnings("Tolerance is 0.5mm [c001].", _hits([chunk]))
    assert len(warnings) == 1 and "0.5" in warnings[0]


def test_extracted_numeric_value_must_match_a_full_literal():
    assert value_support("Total due", "6,391.87", "Total due 6391.87")[0] == "supported"
    assert value_support("Total due", "391.87", "Total due 6391.87")[0] == "unsupported"
