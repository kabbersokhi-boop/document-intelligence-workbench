from dataclasses import replace
import hashlib
import json

import pytest
from fastapi.testclient import TestClient
from reportlab.pdfgen.canvas import Canvas

from diw.api import create_app
from diw.parsing import DoclingParser, DocumentParseError, ParseResult
from diw.pipeline import Workbench
from diw.retrieval import HashEmbedder
from diw.types import ParsedBlock

from test_library import _settings


def test_over_limit_and_invalid_pdfs_are_rejected_before_indexing(tmp_path):
    bench = Workbench(replace(_settings(tmp_path), max_pages=500), embedder=HashEmbedder())
    client = TestClient(create_app(bench))
    pdf = tmp_path / "over-limit.pdf"
    canvas = Canvas(str(pdf))
    for _ in range(501):
        canvas.showPage()
    canvas.save()
    with pdf.open("rb") as source:
        result = client.post("/documents", files={"file": (pdf.name, source)})
    assert result.status_code == 400
    assert "501 pages" in result.json()["detail"] and "500 pages" in result.json()["detail"]
    bad = client.post("/documents", files={"file": ("broken.pdf", b"%PDF-1.7\nIncomplete PDF")})
    assert bad.status_code == 400 and "Could not open" in bad.json()["detail"]
    assert client.get("/documents").json() == []
    assert list(bench.settings.upload_dir.iterdir()) == []


def test_rebuild_preserves_document_identity_approval_and_saved_answers(tmp_path):
    class Recover:
        def parse(self, path, on_status=None):
            assert path.read_bytes() == source.read_bytes()
            return ParseResult([ParsedBlock("text", "Verified opening", 1), ParsedBlock("text", "Verified final evidence", 319)],
                               page_count=319, pages_processed=319)

    settings = replace(_settings(tmp_path), llm_provider="cursor_composer", max_pages=500)
    bench = Workbench(settings, parser=Recover(), embedder=HashEmbedder())
    source = tmp_path / "previous.pdf"
    source.write_bytes(b"Original PDF placeholder for parser stand-in")
    previous = bench.index_parsed([ParsedBlock("text", "Verified opening", 1)], filename=source.name,
                                  page_count=319, sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    folder = bench.workspace.path_for(previous.doc_id)
    manifest = folder / "document.json"
    data = json.loads(manifest.read_text())
    (folder / data.pop("embeddings_file")).rename(folder / "embeddings.npy")
    data["pages_processed"] = 120
    manifest.write_text(json.dumps(data))
    bench.source_pdf(previous.doc_id).write_bytes(source.read_bytes())
    bench.set_cloud_approval(previous.doc_id, previous.sha256, approved=True)
    ledger = settings.data_dir / "cursor_composer_ledger.json"
    saved = {"citations": [{"doc_id": previous.doc_id, "page_start": 1, "excerpt": "Verified opening"}]}
    ledger.write_text(json.dumps([saved]))

    def fail(*args, **kwargs):
        raise DocumentParseError("Read failed")

    bad = Workbench(settings, parser=type("Fail", (), {"parse": fail})(), embedder=HashEmbedder())
    with pytest.raises(DocumentParseError, match="Read failed"):
        bad.ingest(source, source.name)
    assert bad.workspace.load(previous.doc_id).record.truncated
    assert bad.source_pdf(previous.doc_id).read_bytes() == source.read_bytes()

    rebuilt = bench.ingest(source, "other-name.pdf")
    assert rebuilt.doc_id == previous.doc_id and rebuilt.filename == previous.filename
    assert not rebuilt.truncated and rebuilt.chunks[-1].page_start == 319
    assert bench.cloud_eligible(rebuilt)
    assert json.loads(ledger.read_text()) == [saved]
    assert bench.workspace.load(rebuilt.doc_id).record.chunks[-1].text == "Verified final evidence"


def test_cancellation_preserves_parse_checkpoint_and_reuses_it(tmp_path, monkeypatch):
    settings = replace(_settings(tmp_path), max_pages=500)
    bench = Workbench(settings, embedder=HashEmbedder())
    source = tmp_path / "checkpoint.pdf"
    source.write_bytes(b"Fictional report for simulated PDF parser")
    calls = []

    def parse(path, on_status=None):
        calls.append(path)
        return ParseResult([ParsedBlock("text", "End-of-report evidence", 302)], 302, pages_processed=302)

    assert isinstance(bench.parser, DoclingParser)
    monkeypatch.setattr(bench.parser, "parse", parse)
    monkeypatch.setattr("diw.pipeline.available_memory_kib", lambda: 1024 * 1024)

    def stop_after_parsing():
        return bool(calls)

    with pytest.raises(DocumentParseError, match="Indexing cancelled"):
        bench.ingest(source, source.name, cancelled=stop_after_parsing)
    assert not bench.list_documents() and list(settings.upload_dir.iterdir()) == []
    assert (settings.index_dir / ".parse-checkpoint.json").is_file()
    rebuilt = bench.ingest(source, source.name)
    assert len(calls) == 1 and rebuilt.chunks[0].page_start == 302
    assert not (settings.index_dir / ".parse-checkpoint.json").exists()


def test_low_available_memory_stops_before_starting_a_model(tmp_path, monkeypatch):
    bench = Workbench(_settings(tmp_path), embedder=HashEmbedder())
    source = tmp_path / "pressure.pdf"
    source.write_bytes(b"Would otherwise be passed to the parser")
    monkeypatch.setattr("diw.pipeline.available_memory_kib", lambda: 450 * 1024)
    with pytest.raises(DocumentParseError, match="450 MiB"):
        bench.ingest(source, source.name)
    assert not bench.list_documents()
    assert list(bench.settings.upload_dir.iterdir()) == []


def test_default_parser_accepts_the_exact_500_page_boundary(tmp_path):
    pdf = tmp_path / "blank-boundary.pdf"
    canvas = Canvas(str(pdf))
    for _ in range(500):
        canvas.showPage()
    canvas.save()
    result = DoclingParser().parse(pdf)
    assert result.page_count == result.pages_processed == 500
    assert set(result.page_status.values()) == {"blank"}
    assert result.page_status[500] == "blank"


def test_a_failed_image_page_stays_visible_in_coverage(tmp_path, monkeypatch):
    from PIL import Image
    from reportlab.lib.utils import ImageReader

    pdf = tmp_path / "failed-image-page.pdf"
    canvas = Canvas(str(pdf))
    canvas.drawString(48, 620, "A text-only page remains available even when layout also fails.")
    canvas.showPage()
    image = Image.new("RGB", (50, 80), "gray")
    canvas.drawImage(ImageReader(image), 0, 0, 612, 792)
    canvas.showPage()
    canvas.showPage()
    canvas.save()
    parser = DoclingParser()

    def fail_layout(*args, **kwargs):
        raise ValueError("Simulated layout failure")

    monkeypatch.setattr(parser, "_convert", fail_layout)
    result = parser.parse(pdf)
    assert result.page_status == {1: "readable", 2: "failed", 3: "blank"}
    assert result.pages_failed == [2]
    assert any("Page 2 could not be parsed" in warning for warning in result.warnings)
