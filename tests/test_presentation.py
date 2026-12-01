from dataclasses import replace
from io import BytesIO
import json
import re
from threading import Event
import time

from fastapi.testclient import TestClient
from PIL import Image, ImageChops
from reportlab.pdfgen.canvas import Canvas

from diw.api import create_app
from diw.parsing import ParseResult
from diw.pipeline import Workbench
from diw.retrieval import HashEmbedder
from diw.types import ParsedBlock

from test_library import _settings


def _pdf(tmp_path, filename):
    path = tmp_path / filename
    canvas = Canvas(str(path), invariant=1)
    canvas.drawString(80, 620, filename)
    canvas.showPage()
    canvas.save()
    return path


class FixtureParser:
    def parse(self, path, on_status=None):
        return ParseResult([ParsedBlock("text", "Valve RX-435 was recorded at 26 bar.", 1,
                                       boxes=[dict(page=1, x0=.13, y0=.2, x1=.8, y1=.27)])], 1)


class FixtureComposer:
    single_call = True

    def complete(self, messages, **_):
        self.prompt = messages[-1]["content"]
        citation = re.search(r"\[((?:c|s)\d+)\]", self.prompt)[1]
        return f"The reported pressure is 26 bar [{citation}]."

    def record_sources(self, citations, **_):
        self.citations = citations
        return {"run_id": "deterministic-fixture", "reported_model": "local fixture", "request_id": "internal"}


def test_saved_mapping_preview_and_signed_followup(tmp_path):
    settings = replace(_settings(tmp_path), llm_provider="cursor_composer")
    llm = FixtureComposer()
    bench = Workbench(settings, parser=FixtureParser(), embedder=HashEmbedder(), llm=llm)
    pdf = _pdf(tmp_path, "fixture-pressure.pdf")
    record = bench.ingest(pdf, pdf.name)
    doc = record.doc_id
    client = TestClient(create_app(bench))
    assert client.get("/documents").json()[0]["ai_analysis_enabled"] is False
    blocked = client.post("/query", json={"document_id": doc, "doc_ids": [doc], "question": "What pressure?"})
    assert blocked.status_code == 403
    approved = client.put(f"/documents/{doc}/cloud-approval", json={
        "sha256": record.sha256, "approved": True, "authorized_to_share": True,
    })
    assert approved.status_code == 200

    original = {"doc_ids": [doc], "question": "What pressure was recorded for RX-435?"}
    answer = client.post("/query", json=original).json()
    assert answer["receipt"] == {"run_id": "deterministic-fixture", "reported_model": "local fixture"}
    citation = answer["citations"][0]
    assert citation["doc_id"] == doc and citation["page_start"] == 1 and citation["boxes"][0]["x0"] == .13
    followup = dict(original, question="What was its unit?", history=[{"role": "user", "content": original["question"]}])
    assert client.post("/query", json=followup).status_code == 403
    followup["history_token"] = answer["history_token"]
    assert client.post("/query", json=followup).status_code == 200
    assert "User: What pressure was recorded for RX-435?" in llm.prompt

    ledger = settings.data_dir / "cursor_composer_ledger.json"
    saved = {"run_id": "deterministic-fixture", "status": "finished", "question": original["question"],
             "display_answer": answer["text"], "citations": [citation], "fields": []}
    ledger.write_text(json.dumps([saved]))
    assert client.get("/workspace/saved").json()[0]["citations"] == [citation]
    assert client.get(f"/documents/{doc}/pdf").content == pdf.read_bytes()

    page = f"/documents/{doc}/pages/1"
    plain = client.post(page, json={"boxes": []})
    highlighted = client.post(page, json={"boxes": citation["boxes"]})
    assert plain.headers["content-type"] == "image/png"
    difference = ImageChops.difference(Image.open(BytesIO(plain.content)), Image.open(BytesIO(highlighted.content))).getbbox()
    assert difference and difference[0] > 0 and difference[1] > 0


def test_signed_followup_survives_restart_with_the_same_authorized_pdf(tmp_path):
    settings = replace(_settings(tmp_path), llm_provider="cursor_composer")

    def start_backend():
        llm = FixtureComposer()
        bench = Workbench(settings, parser=FixtureParser(), embedder=HashEmbedder(), llm=llm)
        return TestClient(create_app(bench)), bench, llm

    original, bench, _ = start_backend()
    records = []
    for filename in ("pressure.pdf", "another.pdf", "private.pdf"):
        pdf = _pdf(tmp_path, filename)
        records.append(bench.ingest(pdf, filename))
    selected, other, private = records
    for record in (selected, other):
        bench.set_cloud_approval(record.doc_id, record.sha256, approved=True)

    question = "What pressure was recorded for RX-435?"
    initial = original.post("/query", json={"doc_ids": [selected.doc_id], "question": question})
    assert initial.status_code == 200
    history = [{"role": "user", "content": question}]
    token = initial.json()["history_token"]
    assert re.fullmatch(r"[a-f0-9]{64}", token)
    followup = {"doc_ids": [selected.doc_id], "question": "What was its unit?",
                "history": history, "history_token": token}

    restarted, _, llm = start_backend()
    for doc_ids in ([other.doc_id], [selected.doc_id, other.doc_id], [selected.doc_id, private.doc_id]):
        assert restarted.post("/query", json={**followup, "doc_ids": doc_ids}).status_code == 403
    assert restarted.post("/query", json={**followup, "history": [
        {"role": "user", "content": "An altered question."},
    ]}).status_code == 403
    assert not hasattr(llm, "prompt")
    continued = restarted.post("/query", json=followup)
    assert continued.status_code == 200, continued.json()
    assert f"User: {question}" in llm.prompt
    assert continued.json()["history_token"] != token


def test_upload_job_reports_progress_and_cancels_before_publication(tmp_path):
    entered = Event()
    release = Event()

    class Pausable:
        def parse(self, path, on_status):
            on_status("Reading layout · page 1")
            entered.set()
            assert release.wait(10)
            on_status("Saving the index")
            return ParseResult([ParsedBlock("text", "Fixture page", 1)], 1)

    bench = Workbench(_settings(tmp_path), parser=Pausable(), embedder=HashEmbedder())
    client = TestClient(create_app(bench))
    try:
        submitted = client.post("/workspace/uploads", files={"file": ("new.pdf", b"%PDF deterministic fixture")})
        assert submitted.status_code == 202 and entered.wait(5)
        path = "/workspace/uploads/" + submitted.json()["id"]
        assert client.get(path).json()["message"] == "Reading layout · page 1"
        assert client.delete(path).json()["message"] == "Stopping after the current batch"
    finally:
        release.set()
    end = time.monotonic() + 5
    while (state := client.get(path).json()["state"]) == "processing" and time.monotonic() < end:
        time.sleep(.01)
    assert state == "cancelled"
    assert client.get("/documents").json() == []
    assert list(bench.settings.upload_dir.iterdir()) == []


def test_classification_override_survives_restart_and_selects_checklist_without_reindex(tmp_path):
    settings = replace(_settings(tmp_path), llm_provider="cursor_composer")

    class ChecklistComposer(FixtureComposer):
        def complete(self, messages, **_):
            self.prompt = messages[-1]["content"]
            return '{"summary":"", "fields":[]}'

    llm = ChecklistComposer()

    def new_bench():
        return Workbench(settings, parser=FixtureParser(), embedder=HashEmbedder(), llm=llm)

    bench = new_bench()
    pdf = _pdf(tmp_path, "pressure.pdf")
    record = bench.ingest(pdf, pdf.name)
    doc = f"/documents/{record.doc_id}"
    app = TestClient(create_app(bench))
    folder = bench.workspace.path_for(record.doc_id)
    manifest = folder / "document.json"
    contents = json.loads(manifest.read_text())
    # Simulate a v1 manifest whose first pass was misleading. Classification
    # reads saved chunks and preserves the original v1 label for provenance.
    contents.pop("classifier_version")
    contents["classification"] = "invoice"
    manifest.write_text(json.dumps(contents))
    manifest_bytes = manifest.read_bytes()
    vectors = {file.name: file.stat().st_mtime_ns for file in folder.glob("embeddings*.npy")}
    assert app.put(f"{doc}/classification", json={"classification": "unknown"}).status_code == 422
    assert app.put(f"{doc}/classification", json={"classification": "material_test_certificate"}).status_code == 200
    restarted = TestClient(create_app(new_bench()))
    details = restarted.get(f"{doc}/details").json()
    assert details["classification"] == "material_test_certificate"
    assert details["indexed_classification"] == "invoice" and details["detected_classification"] == "other"
    assert "chemical composition" in details["instruction"]
    assert not restarted.get("/documents").json()[0]["ai_analysis_enabled"]
    assert restarted.post(f"{doc}/workflow").status_code == 403
    assert not hasattr(llm, "prompt")
    assert restarted.put(f"{doc}/cloud-approval", json={
        "sha256": record.sha256, "approved": True, "authorized_to_share": True,
    }).status_code == 200
    result = restarted.post(f"{doc}/workflow")
    assert result.status_code == 200 and result.json()["classification"] == "material_test_certificate"
    assert "chemical composition" in llm.prompt
    assert restarted.put(f"{doc}/classification", json={"classification": None}).json()["classification"] == "other"
    assert manifest.read_bytes() == manifest_bytes
    assert vectors == {file.name: file.stat().st_mtime_ns for file in folder.glob("embeddings*.npy")}
