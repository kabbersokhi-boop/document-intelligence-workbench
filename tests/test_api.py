from fastapi.testclient import TestClient

from diw.config import Settings
from diw.pipeline import Workbench
from diw.retrieval import HashEmbedder
from diw.types import ParsedBlock
from diw.api import create_app


def _bench(tmp_path) -> Workbench:
    settings = Settings(
        llm_provider="groq",
        groq_api_key="gsk_test_secret_value",
        groq_model="llama-3.3-70b-versatile",
        groq_fallbacks=[],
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
        context_chars=4000,
        groq_timeout=30,
        app_password="",
    )

    class Answer:
        last_model = "fake"

        def complete(self, messages, **kwargs):
            if kwargs.get("json_mode"):
                return '{"summary":"Parties are stated [c000].","fields":[]}'
            return "The parties include Northwind and Helios [c000]."

    return Workbench(settings, embedder=HashEmbedder(), reranker=None, llm=Answer())


def test_health_query_and_workflow(tmp_path):
    bench = _bench(tmp_path)
    record = bench.index_parsed(
        [
            ParsedBlock("heading", "Agreement", 1, level=1),
            ParsedBlock("text", "This agreement is between Northwind Analytics Ltd and Helios Clinics Group.", 1),
            ParsedBlock("text", "Termination for convenience requires 30 days written notice.", 2),
        ],
        filename="services_agreement.pdf",
        page_count=2,
    )
    client = TestClient(create_app(bench))
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["documents"] == 1
    listed = client.get("/documents")
    assert listed.json()[0]["doc_id"] == record.doc_id
    asked = client.post("/query", json={"question": "Who are the parties?", "doc_id": record.doc_id})
    assert asked.status_code == 200
    body = asked.json()
    assert "Northwind" in body["text"]
    assert body["citations"][0]["doc_id"] == record.doc_id
    missing = client.post("/query", json={"question": "Who?", "doc_id": "deadbeef"})
    assert missing.status_code == 404
    ran = client.post(f"/documents/{record.doc_id}/workflow")
    assert ran.status_code == 200
    assert ran.json()["classification"] == "contract"
