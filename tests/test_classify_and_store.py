from diw.chunking import chunk_blocks
from diw.classify import classify_blocks
from diw.config import Settings
from diw.demo_corpus import agreement_blocks
from diw.pipeline import Workbench
from diw.retrieval import HashEmbedder
from diw.types import ParsedBlock


def test_sample_agreement_classifies_as_a_contract():
    label, reason = classify_blocks(agreement_blocks())
    assert label == "contract"
    assert "agreement" in reason


def test_technical_report_cues_are_not_left_as_other():
    label, _reason = classify_blocks(
        [
            ParsedBlock("heading", "Docling Technical Report", page=1, level=1),
            ParsedBlock("text", "It uses a table structure model called TableFormer.", page=1),
        ]
    )
    assert label == "technical"


def test_sparse_text_stays_other():
    label, _reason = classify_blocks([ParsedBlock("text", "Hello there.", page=1)])
    assert label == "other"


def test_workspace_roundtrip_and_search(tmp_path):
    settings = Settings(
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
        context_chars=4000,
        groq_timeout=30,
        app_password="",
    )
    bench = Workbench(settings, embedder=HashEmbedder(), reranker=None, llm=object())
    record = bench.index_parsed(agreement_blocks(), filename="services_agreement.pdf", page_count=3)
    assert record.classification == "contract"
    reloaded = Workbench(settings, embedder=HashEmbedder(), reranker=None, llm=object())
    loaded = reloaded.get(record.doc_id)
    assert [chunk.chunk_id for chunk in loaded.record.chunks] == [chunk.chunk_id for chunk in record.chunks]
    hits = reloaded.search(record.doc_id, "monthly fee for document review")
    assert any(hit.chunk.kind == "table" and "450" in hit.chunk.text for hit in hits)
    assert chunk_blocks(agreement_blocks())[0].section_path
    reloaded.delete(record.doc_id)
    assert reloaded.list_documents() == []
