"""Checks for the handover pass. These tests do not load Docling or BGE."""

from pathlib import Path

import httpx
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from diw.config import Settings
from diw.cursor_composer import CursorComposerLLM
from diw.followup import expand_followup
from diw.generation import GenerationError, _clean_fields, build_llm, value_support
from diw.parsing import (
    DoclingParser,
    _conversion_notes,
    group_page_runs,
    ocr_required_pages,
    supplement_missing_layout,
)
from diw.pipeline import Workbench
from diw.retrieval import HashEmbedder, _bm25_order, build_bm25
from diw.types import Chunk, ParsedBlock
from diw.workflows import decide_fields


def test_ocr_is_chosen_per_page():
    digital = {1: 200, 2: 180, 3: 90}
    assert ocr_required_pages(digital, set(), enabled=True, page_count=3) == []
    scanned = {1: 0, 2: 3, 3: 0}
    assert ocr_required_pages(scanned, set(), enabled=True, page_count=3) == [1, 2, 3]
    mixed = {1: 220, 2: 0, 3: 180}
    assert ocr_required_pages(mixed, set(), enabled=True, page_count=3) == [2]
    assert group_page_runs(3, {2}) == [(False, 1, 1), (True, 2, 2), (False, 3, 3)]
    # A rich text layer does not cancel OCR on a page that also holds a large image.
    assert ocr_required_pages({1: 300}, {1}, enabled=True, page_count=1) == [1]
    assert ocr_required_pages(mixed, {2}, enabled=False, page_count=3) == []


def test_letterhead_uses_region_ocr_even_next_to_a_page_covering_scan(tmp_path):
    bitmap = tmp_path / "bitmap.png"
    Image.new("RGB", (100, 100), "#dfdfdf").save(bitmap)
    pdf = tmp_path / "mixed.pdf"
    canvas = Canvas(str(pdf), pagesize=letter)
    for image_height in (120, 740, 120):
        canvas.drawImage(str(bitmap), 0, 792 - image_height, width=612, height=image_height)
        canvas.drawString(36, 28, "This page contains a reliable native text layer with reference numbers.")
        canvas.showPage()
    canvas.save()

    modes = []

    class RecordingParser(DoclingParser):
        def _parse_span(self, path, start, end, status):
            modes.append((start, end, self._active_ocr, self._full_page_ocr))
            blocks = [ParsedBlock("text", "Native text for the parser mode test", n) for n in range(start, end + 1)]
            return blocks, [], [], 0

    RecordingParser(ocr=True).parse(pdf)
    assert modes == [(1, 1, True, False), (3, 3, True, False), (2, 2, True, True)]


def test_partial_conversion_is_named_without_an_exception():
    class Result:
        status = "PARTIAL_SUCCESS"
        errors = ["page 4 had no cells"]

    notes = _conversion_notes(Result())
    assert any("partial conversion" in note for note in notes)
    assert any("page 4" in note for note in notes)


def test_split_text_cells_are_rebuilt_into_one_row():
    path = Path(__file__).resolve().parents[1] / "samples" / "regression" / "seal_kit_plain.pdf"
    blocks = [
        ParsedBlock("heading", "Visit 40", page=1, level=2),
        ParsedBlock("text", "Site visit 40. Filter pressure normal. No unscheduled parts were replaced on this visit.", page=1),
        ParsedBlock("heading", "Parts used", page=1, level=3),
        ParsedBlock("text", "Part Qty Unit cost USD", page=1),
        ParsedBlock("text", "Seal kit SK-12 2", page=1),
        ParsedBlock("text", "44.20", page=1),
    ]
    warnings: list[str] = []
    supplement_missing_layout(path, blocks, 1, warnings)
    rows = [" | ".join(row) for block in blocks if block.kind == "table" for row in (block.table_rows or [])]
    assert any("SK-12" in row and "44.20" in row for row in rows)
    assert not any(block.kind == "text" and block.text.strip() == "44.20" for block in blocks)
    assert any("not a TableFormer result" in warning for warning in warnings)


def test_one_row_text_layer_recovers_real_cells(tmp_path):
    path = tmp_path / "seal_kit_onerow.pdf"
    _write_one_row(path)
    blocks: list[ParsedBlock] = []
    warnings: list[str] = []
    supplement_missing_layout(path, blocks, 1, warnings)
    tables = [block for block in blocks if block.kind == "table"]
    assert tables, warnings
    row_text = " ".join(" ".join(row) for row in tables[0].table_rows or [])
    assert "SK-12" in row_text
    assert "44.20" in row_text
    assert any("not a TableFormer result" in warning for warning in warnings)
    assert all(block.kind != "table" or block.table_rows for block in blocks)


def test_value_must_appear_in_the_quote():
    chunk = Chunk(
        "c003",
        "table",
        "Document review fee: 450 USD\nSK-12 | 44.20\nSK-9 | 9.10",
        2,
        2,
        ["Fees"],
        "Document review fee: 450 USD",
    )
    by_id = {"c003": chunk}

    wrong_number = _one(
        by_id,
        name="Document review fee",
        value="900",
        quote="Document review fee",
    )
    assert wrong_number["quote_verified"] is True
    assert wrong_number["support_status"] == "unsupported"
    assert wrong_number["grounded"] is False

    wrong_unit = _one(by_id, name="Document review fee", value="450 EUR", quote="Document review fee: 450 USD")
    assert wrong_unit["support_status"] == "unsupported"
    assert "eur" in wrong_unit["support_reason"].lower()

    wrong_row = _one(
        by_id,
        name="SK-12 unit cost",
        value="9.10",
        quote="SK-12 | 44.20\nSK-9 | 9.10",
    )
    assert wrong_row["support_status"] == "unsupported"
    assert "row" in wrong_row["support_reason"].lower()

    missing_quote = _one(by_id, name="Document review fee", value="450", quote="")
    assert missing_quote["support_status"] == "missing_quote"
    assert missing_quote["grounded"] is False

    unknown = _one(
        by_id,
        name="Document review fee",
        value="450",
        quote="Document review fee: 450 USD",
        citation="c999",
    )
    assert unknown["citation_ids"] == []
    assert unknown["grounded"] is False

    right = _one(by_id, name="Document review fee", value="450 USD", quote="Document review fee: 450 USD")
    assert right["support_status"] == "supported"
    assert right["grounded"] is True

    status, _reason = value_support(
        "Liability",
        "The supplier accepted unlimited liability",
        "The supplier may accept liability if notified",
    )
    assert status == "unverified_interpretation"


def test_wrong_value_and_missing_fields_do_not_pass():
    supported = {
        "name": "Document review fee",
        "value": "450 USD",
        "citation_ids": ["c003"],
        "quote": "Document review fee: 450 USD",
        "quote_verified": True,
        "grounded": True,
        "support_status": "supported",
    }
    wrong = {
        **supported,
        "name": "Document review fee",
        "value": "900",
        "grounded": False,
        "support_status": "unsupported",
        "support_reason": "The quote does not contain the value 900.",
    }
    verdict = decide_fields([wrong], "The fee is 450 [c003].")
    assert verdict["decision"] == "review"
    assert verdict["accepted_fields"] == []
    assert "900" in verdict["rejected_fields"][0]["reason"]

    missing = decide_fields([supported], "Fee [c003].", required=["late fee"])
    assert missing["decision"] == "review"
    assert any("late fee" in note for note in missing["notes"])

    interpretation = decide_fields(
        [
            {
                **supported,
                "name": "Liability",
                "value": "unlimited liability",
                "grounded": False,
                "support_status": "unverified_interpretation",
                "support_reason": "The quote does not state this interpretation.",
            }
        ],
        "See [c003].",
    )
    assert interpretation["decision"] == "review"
    assert interpretation["accepted_fields"] == []

    absent = decide_fields(
        [
            {
                "name": "colour",
                "value": "blue",
                "citation_ids": [],
                "quote": "the housing is blue",
                "quote_verified": False,
                "grounded": False,
                "support_status": "supported",
            }
        ],
        "No citation here.",
    )
    assert absent["decision"] == "fail"
    assert "no citation" in absent["rejected_fields"][0]["reason"].lower()


def test_followup_pronoun_uses_the_previous_question(tmp_path):
    assert expand_followup("What is the invoice total?", None) == "What is the invoice total?"
    history = [{"role": "user", "content": "Which part is seal kit SK-12?"}, {"role": "assistant", "content": "Listed."}]
    assert "SK-12" in expand_followup("What did it cost?", history)
    bench = Workbench(_settings(tmp_path), embedder=HashEmbedder(), reranker=None, llm=_Answer())
    blocks = [ParsedBlock("text", f"Visit {number} cost centre note {number}.", page=1) for number in range(1, 8)]
    blocks.append(ParsedBlock("heading", "Cabinet", page=2, level=1))
    blocks.append(ParsedBlock("text", "The blue cabinet is in room 4.", page=2))
    blocks.append(ParsedBlock("heading", "Seal kit", page=3, level=1))
    blocks.append(ParsedBlock("text", "Seal kit SK-12 price is 44.20 USD.", page=3))
    record = bench.index_parsed(blocks, filename="parts.pdf", page_count=2)
    bm25 = build_bm25(record.chunks)
    price_at = [index for index, chunk in enumerate(record.chunks) if "44.20" in chunk.text]
    assert price_at
    plain_order = _bm25_order("What did it cost?", bm25, 5)
    assert not any(index in plain_order for index in price_at)
    expanded = expand_followup("What did it cost?", history)
    assert any(index in _bm25_order(expanded, bm25, 5) for index in price_at)
    seen: list[str] = []
    real_search = bench.search

    def spy(doc_id, query, **kwargs):
        seen.append(query)
        return real_search(doc_id, query, **kwargs)

    bench.search = spy
    bench.ask(record.doc_id, "What did it cost?", history=None, use_rerank=False)
    followed = bench.ask(record.doc_id, "What did it cost?", history=history, use_rerank=False)
    assert seen[0] == "What did it cost?"
    assert "SK-12" in seen[1]
    assert any("expanded this follow-up" in warning for warning in followed.warnings)


def test_cursor_adapter_never_creates_an_agent(tmp_path):
    transport = _CursorTransport()
    client = _composer(tmp_path, transport)
    text = client.complete([{"role": "user", "content": "What is 2 plus 2?"}], json_mode=True)
    assert text == "four"
    paths = [path for _method, path, _body in transport.calls]
    assert "/v1/agents" not in paths
    assert not any(path == "/v0/secrets" or path.endswith("/secrets") for _method, path, _body in transport.calls)
    posted = [body for method, path, body in transport.calls if method == "POST"]
    assert len(posted) == 1
    assert b'"mcpServers": []' in posted[0] or b'"mcpServers":[]' in posted[0]
    assert b"JSON object" in posted[0]

    blocked = _CursorTransport(repos=["other-repo"])
    try:
        _composer(tmp_path, blocked).complete([{"role": "user", "content": "hi"}])
    except GenerationError as exc:
        assert "no-repository" in str(exc)
    else:
        raise AssertionError("a repository agent was accepted")
    assert not any(method == "POST" for method, _path, _body in blocked.calls)

    capped = _CursorTransport()
    ledger = tmp_path / "ledger.json"
    ledger.write_text("[" + ",".join('{"run_id":"old","status":"finished"}' for _ in range(5)) + "]", encoding="utf-8")
    try:
        _composer(tmp_path, capped, ledger).complete([{"role": "user", "content": "hi"}])
    except GenerationError as exc:
        assert "exhausted" in str(exc)
    else:
        raise AssertionError("the cap submitted another run")

    busy = _CursorTransport(run_status="running")
    busy_ledger = tmp_path / "busy.json"
    busy_ledger.write_text('[{"run_id":"run-9","status":"submitted"}]', encoding="utf-8")
    try:
        _composer(tmp_path, busy, busy_ledger).complete([{"role": "user", "content": "hi"}])
    except GenerationError as exc:
        assert "was not resubmitted" in str(exc)
    else:
        raise AssertionError("an in-flight run was submitted again")
    assert not any(method == "POST" for method, _path, _body in busy.calls)

    denied = _CursorTransport(agent_status=401)
    try:
        _composer(tmp_path, denied).complete([{"role": "user", "content": "hi"}])
    except GenerationError as exc:
        message = str(exc)
    else:
        raise AssertionError("a rejected key continued")
    assert "Cursor rejected the API key" in message
    assert "cursor_test_secret_value" not in message

    settings = _settings(tmp_path)
    settings = Settings(**{**settings.__dict__, "llm_provider": "cursor_composer"})
    built = build_llm(settings)
    assert built.model_id == "composer-2.5"
    assert not any(method == "POST" and path == "/v1/agents" for method, path, _body in transport.calls)


class _CursorTransport(httpx.BaseTransport):
    def __init__(self, *, repos=None, run_status="finished", agent_status=200):
        self.repos = repos or []
        self.run_status = run_status
        self.agent_status = agent_status
        self.calls = []

    def handle_request(self, request):
        body = request.content or b""
        path = request.url.path
        self.calls.append((request.method, path, body))
        if path == "/v1/agents/agent-1":
            if self.agent_status != 200:
                return httpx.Response(self.agent_status, json={"error": "no"})
            return httpx.Response(200, json={"id": "agent-1", "repos": self.repos, "env": {"id": "env-1"}, "status": "IDLE"})
        if path == "/v1/environments/env-1":
            return httpx.Response(200, json={"id": "env-1", "owner": "personal", "repos": [], "versionId": "2026-11-30"})
        if path == "/v1/agents/agent-1/runs" and request.method == "POST":
            return httpx.Response(200, json={"id": "run-1"})
        if path == "/v1/agents/agent-1/runs/run-1":
            return httpx.Response(200, json={"status": self.run_status, "text": "four"})
        if path == "/v1/agents/agent-1/runs/run-9":
            return httpx.Response(200, json={"status": "running"})
        return httpx.Response(404, json={"error": "unexpected"})


def _composer(tmp_path, transport, ledger: Path | None = None) -> CursorComposerLLM:
    return CursorComposerLLM(
        api_key="cursor_test_secret_value",
        agent_id="agent-1",
        environment_id="env-1",
        timeout=0.05,
        max_runs=5,
        mcp_reviewed="2026-11-30",
        inheritance_reviewed=True,
        ledger_path=ledger or (tmp_path / "composer-ledger.json"),
        transport=transport,
    )


def _settings(tmp_path) -> Settings:
    return Settings(
        llm_provider="groq",
        groq_api_key="",
        groq_model="llama-3.3-70b-versatile",
        groq_fallbacks=["qwen/qwen3.8-27b"],
        xai_api_key="",
        xai_model="grok-4.7",
        xai_base_url="https://api.x.ai/v1",
        embed_model="hash",
        rerank=False,
        rerank_model="",
        data_dir=tmp_path / "data",
        ocr=False,
        max_pages=5,
        max_upload_mb=5,
        context_chars=8000,
        groq_timeout=30,
        app_password="",
    )


class _Answer:
    last_model = "fake"

    def complete(self, messages, **kwargs):
        return "See the source [c000]."


def _one(by_id, *, name, value, quote, citation="c003"):
    fields, _warnings = _clean_fields(
        [{"name": name, "value": value, "citation_ids": [citation], "quote": quote}],
        by_id,
    )
    return fields[0]


def _write_one_row(path: Path) -> None:
    styles = getSampleStyleSheet()
    table = Table(
        [["Part", "Qty", "Unit cost USD"], ["Seal kit SK-12", "2", "44.20"]],
        colWidths=[180, 70, 120],
    )
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.4, colors.black),
                ("FONTSIZE", (0, 0), (-1, -1), 11),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story = [
        Paragraph("Visit 40", styles["Heading2"]),
        Paragraph(
            "Site visit 40. Filter pressure normal. No unscheduled parts were replaced on this visit.",
            styles["BodyText"],
        ),
        Paragraph("Parts used", styles["Heading3"]),
        Spacer(1, 8),
        table,
    ]
    SimpleDocTemplate(str(path), pagesize=letter).build(story)
