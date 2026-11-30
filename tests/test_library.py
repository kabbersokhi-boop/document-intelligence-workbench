from diw.chunking import chunk_blocks
from diw.config import Settings
from diw.corpus import INVOICE_TEXT, LIBRARY_QUESTIONS
from diw.generation import GroundedGenerator, resolve_citations
from diw.pipeline import Workbench
from diw.retrieval import HashEmbedder, fuse_library
from diw.types import Chunk, Hit, ParsedBlock
from diw.workflows import instruction_for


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


def test_library_fusion_prefers_the_document_that_ranks_the_fact_first():
    good = Hit(Chunk("c000", "text", "tolerance 0.05", 1, 1, [], "tolerance 0.05"), 9.0, 1, 1, doc_id="a", filename="spec.pdf")
    weak = Hit(Chunk("c000", "text", "other", 1, 1, [], "other"), 99.0, 1, 1, doc_id="b", filename="note.pdf")
    later = Hit(Chunk("c001", "text", "also", 1, 1, [], "also"), 1.0, 2, 2, doc_id="b", filename="note.pdf")
    # The raw score on `weak` is higher and must not win. Only rank is fused.
    fused = fuse_library([[good], [weak, later]], k=2)
    assert fused[0].filename == "spec.pdf"
    assert fused[0].doc_id == "a"
    assert fused[0].chunk.chunk_id == "c000"


def test_aliases_keep_two_documents_with_the_same_chunk_id(tmp_path):
    bench = Workbench(_settings(tmp_path), embedder=HashEmbedder(), reranker=None, llm=object())
    spec = bench.index_parsed(
        [ParsedBlock("heading", "Specification", 1, level=1), ParsedBlock("text", "Calibrate every 90 days against 2.500 kg. Ingress IP67.", 1)],
        filename="helios_parts_spec.pdf",
        page_count=1,
    )
    invoice = bench.index_parsed(
        [ParsedBlock("text", INVOICE_TEXT, page=1)],
        filename="helios_invoice_scan.pdf",
        page_count=1,
    )
    assert spec.classification == "technical"
    assert invoice.classification == "invoice"
    hits = bench.search_library("total due on invoice INV-2026-1844", use_rerank=False)
    assert hits[0].filename == "helios_invoice_scan.pdf"
    assert "6391.87" in hits[0].chunk.text
    assert hits[0].cite_id == "s00"

    class AliasLLM:
        last_model = "fake"

        def complete(self, messages, **kwargs):
            import re

            content = messages[-1]["content"]
            match = re.search(r"\[(s\d+)\][\s\S]{0,1200}6391\.87", content)
            alias = match.group(1) if match else "s00"
            return f"Invoice INV-2026-1844 totals 6391.87 and was issued by Northwind. [{alias}]"

    bench._llm = AliasLLM()
    result = bench.ask_library("Which invoice bills Helios for HS-440-A?", use_rerank=False)
    assert result.citations
    assert result.citations[0].filename == "helios_invoice_scan.pdf"
    assert result.citations[0].doc_id == invoice.doc_id


def test_same_chunk_id_in_two_hits_does_not_collapse():
    left = Hit(Chunk("c000", "text", "from the invoice 6391.87", 1, 1, [], "invoice"), 1.0, 1, 1, doc_id="inv", filename="invoice.pdf", cite_id="s00")
    right = Hit(Chunk("c000", "text", "from the specification 0.05", 1, 1, [], "spec"), 1.0, 1, 1, doc_id="spec", filename="spec.pdf", cite_id="s01")
    text, citations, unknown = resolve_citations("The total is 6391.87 [s00]. The tolerance is 0.05 [s01].", [left, right])
    assert unknown == []
    assert [item.filename for item in citations] == ["invoice.pdf", "spec.pdf"]
    assert "6391.87" in citations[0].excerpt
    assert "0.05" in citations[1].excerpt
    assert "[s00]" in text and "[s01]" in text


def test_workflow_writes_the_class_instruction(tmp_path):
    class JsonLLM:
        last_model = "fake"

        def complete(self, messages, **kwargs):
            blob = messages[-1]["content"]
            assert "invoice number" in blob
            return (
                '{"summary":"Total due is 6391.87 [c000].",'
                '"fields":[{"name":"invoice","value":"INV-2026-1844","citation_ids":["c000"],"quote":"INV-2026-1844"}]}'
            )

    bench = Workbench(_settings(tmp_path), embedder=HashEmbedder(), reranker=None, llm=JsonLLM())
    record = bench.index_parsed(
        [ParsedBlock("text", INVOICE_TEXT, page=1)],
        filename="helios_invoice_scan.pdf",
        page_count=1,
    )
    payload = bench.run_workflow(record.doc_id, use_rerank=False)
    assert payload["classification"] == "invoice"
    assert payload["instruction"] == instruction_for("invoice")
    saved = tmp_path / "data" / "index" / record.doc_id / "workflow.json"
    assert saved.is_file()
    assert payload["fields"][0]["quote_verified"] is True


def test_library_prompt_uses_aliases_and_filenames():
    chunk = chunk_blocks([ParsedBlock("text", "Priority support resolves in 4 hours.", page=1)])[0]
    hit = Hit(chunk, 1.0, 1, 1, doc_id="r", filename="helios_ops_runbook.pdf", cite_id="s00")

    class Capture:
        last_model = "fake"

        def __init__(self):
            self.messages = []

        def complete(self, messages, **kwargs):
            self.messages.append(messages)
            return "Priority support resolves in 4 hours [s00]."

    llm = Capture()
    result = GroundedGenerator(llm).answer("resolution target?", [hit], filename="library", library=True)
    prompt = llm.messages[0][1]["content"]
    assert "[s00]" in prompt
    assert "helios_ops_runbook.pdf" in prompt
    assert result.citations[0].chunk_id == chunk.chunk_id
    assert any(item["id"] == "sla" for item in LIBRARY_QUESTIONS)
