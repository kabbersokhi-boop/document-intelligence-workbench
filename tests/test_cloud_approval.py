from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from diw.api import create_app
from diw.parsing import ParseResult
from diw.pipeline import CloudAccessError, Workbench
from diw.retrieval import HashEmbedder
from diw.types import ParsedBlock

from test_library import _settings


class LocalParser:
    def parse(self, path, on_status=None):
        return ParseResult([ParsedBlock("text", path.read_text(), 1)], page_count=1)


class Capture:
    single_call = True

    def __init__(self):
        self.prompts = []

    def complete(self, messages, **kwargs):
        self.prompts.append(messages[-1]["content"])
        return "Verified [c000]."


def test_approval_persists_and_blocks_every_unapproved_analysis_path(tmp_path):
    settings = replace(_settings(tmp_path), llm_provider="cursor_composer")
    provider = Capture()

    def bench():
        return Workbench(settings, parser=LocalParser(), embedder=HashEmbedder(), llm=provider)

    app = bench()
    first = tmp_path / "fresh.pdf"
    first.write_text("Serial QJ-120 identifies a synthetic generator.")
    left = app.ingest(first, first.name)
    second = tmp_path / "another.pdf"
    second.write_text("PRIVATE_MARKER identifies the private generator.")
    right = app.ingest(second, second.name)
    assert "QJ-120" in app.search(left.doc_id, "serial")[0].chunk.text
    for send in (
        lambda: app.ask(left.doc_id, "What is the serial?"),
        lambda: app.ask_library("What is the serial?"),
        lambda: app.ask_library("What is the serial?", doc_ids=[left.doc_id, right.doc_id]),
        lambda: app.extract(left.doc_id, "Serial"),
        lambda: app.summarise(left.doc_id),
        lambda: app.run_workflow(left.doc_id),
    ):
        with pytest.raises(CloudAccessError):
            send()
    assert not provider.prompts
    with pytest.raises(CloudAccessError):
        app.set_cloud_approval(left.doc_id, right.sha256, approved=True)
    app.set_cloud_approval(left.doc_id, left.sha256, approved=True)

    reloaded = bench()
    assert reloaded.cloud_eligible(left)
    with pytest.raises(CloudAccessError):
        reloaded.ask_library("What is the serial?", doc_ids=[left.doc_id, right.doc_id])
    prior = [{"role": "user", "content": "What is the serial?"}]
    sent = reloaded.ask(left.doc_id, prior[0]["content"])
    reloaded.ask(left.doc_id, "What is it used for?", prior, history_token=sent.history_token)
    assert "QJ-120" in provider.prompts[-1]
    assert "User: What is the serial?" in provider.prompts[-1]
    assert all("PRIVATE_MARKER" not in prompt for prompt in provider.prompts)

    with pytest.raises(CloudAccessError):
        reloaded.ask(left.doc_id, "What is it used for?", [{"role": "user", "content": "PRIVATE_MARKER"}],
                     history_token=sent.history_token)
    with pytest.raises(CloudAccessError):
        reloaded.ask(left.doc_id, "What is it used for?", [*prior, {"role": "assistant", "content": "PRIVATE_MARKER"}],
                     history_token=sent.history_token)
    app.set_cloud_approval(right.doc_id, right.sha256, approved=True)
    with pytest.raises(CloudAccessError):
        reloaded.ask_library("What is it used for?", prior, doc_ids=[right.doc_id, left.doc_id],
                             history_token=sent.history_token)
    local_pdf = app.source_pdf(left.doc_id)
    local_pdf.write_text("The archived file was replaced.")
    with pytest.raises(CloudAccessError, match="could not be verified"):
        reloaded.ask(left.doc_id, "What is the serial?")
    assert app.ingest(first, first.name).doc_id == left.doc_id
    assert local_pdf.read_bytes() == first.read_bytes()
    app.set_cloud_approval(left.doc_id, left.sha256, approved=False)
    with pytest.raises(CloudAccessError):
        reloaded.ask(left.doc_id, "What is the serial?")
    assert len(provider.prompts) == 2


def test_api_requires_attestation_and_exact_hash(tmp_path):
    provider = Capture()
    bench = Workbench(replace(_settings(tmp_path), llm_provider="cursor_composer"),
                      parser=LocalParser(), embedder=HashEmbedder(), llm=provider)
    client = TestClient(create_app(bench))
    upload = client.post("/documents", files={"file": ("unfamiliar.pdf", b"The sample serial is ML-20.")})
    assert upload.status_code == 200
    assert client.get("/workspace/options").json()["authorization_required"] is True
    record = client.get("/documents").json()[0]
    doc_id = record["doc_id"]
    assert record["ai_analysis_enabled"] is False
    query = {"doc_ids": [doc_id], "question": "What is the serial?"}
    approval = {"approved": True, "sha256": record["sha256"]}
    url = f"/documents/{doc_id}/cloud-approval"
    assert client.post("/query", json=query).status_code == 403
    assert client.put(url, json=approval).status_code == 400
    assert client.put(url, json={**approval, "authorized_to_share": True, "sha256": "0" * 64}).status_code == 403
    assert not provider.prompts
    assert client.put(url, json={**approval, "authorized_to_share": True}).status_code == 200
    assert client.post("/query", json=query).status_code == 200
    assert "ML-20" in provider.prompts[0]
    assert client.put(url, json={**approval, "approved": False}).status_code == 200
    assert client.post("/query", json=query).status_code == 403
    assert len(provider.prompts) == 1


def test_workspace_wide_ai_access_covers_existing_and_new_documents(tmp_path, monkeypatch):
    settings = replace(_settings(tmp_path), llm_provider="cursor_composer")
    provider = Capture()
    original = Workbench(settings, parser=LocalParser(), embedder=HashEmbedder(), llm=provider)
    source = tmp_path / "existing.pdf"
    source.write_text("The existing synthetic generator has serial ML-20.")
    existing = original.ingest(source, source.name)
    assert not original.cloud_eligible(existing)

    def make_workbench(config):
        return Workbench(config, parser=LocalParser(), embedder=HashEmbedder(), llm=provider)

    monkeypatch.setattr("diw.api.load_settings", lambda: replace(settings, cursor_ai_always_on=True))
    monkeypatch.setattr("diw.api.Workbench", make_workbench)
    app = create_app()
    bench = app.state.workbench
    client = TestClient(app)
    assert client.get("/workspace/options").json()["authorization_required"] is False
    upload = client.post("/documents", files={"file": ("new.pdf", b"The new synthetic generator has serial QJ-120.")})
    assert upload.status_code == 200
    new_id = upload.json()["doc_id"]
    assert {row["doc_id"] for row in client.get("/documents").json() if row["ai_analysis_enabled"]} == {
        existing.doc_id,
        new_id,
    }
    query = {"doc_ids": [existing.doc_id, new_id], "question": "Compare both serial numbers."}
    assert client.post("/query", json=query).status_code == 200
    assert "ML-20" in provider.prompts[0]
    assert "QJ-120" in provider.prompts[0]

    bench.source_pdf(new_id).write_text("The archived file was replaced.")
    assert client.post("/query", json=query).status_code == 403
    assert len(provider.prompts) == 1
