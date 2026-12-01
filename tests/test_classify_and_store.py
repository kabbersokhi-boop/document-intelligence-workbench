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


def test_structural_classification_avoids_document_references_and_ambiguous_headings():
    samples = [
        ("MASTER SUPPLY AGREEMENT", "This agreement sets the effective date. Supplier invoices must show invoice number and amount due.", "contract"),
        ("PURCHASE ORDER", "Supplier items: Unit price USD and quantities. Invoice number required for billing.", "purchase_order"),
        ("SUPPLIER INVOICE", "Purchase order: PO-6521. Contract: CT-2170. Invoice date: 10 Nov.", "invoice"),
        ("MILL TEST CERTIFICATE EN 10204 3.1", "Heat number H774. Chemical composition: C 0.18%. Tensile strength 520 MPa.", "material_test_certificate"),
        ("Quality inspection report", "Inspection date: 18 Nov. Nonconformity: measured diameter was outside tolerance.", "quality_inspection_report"),
        ("FY26 Financial Results", "Revenue and operating margin were reported under IFRS for the year ended 31 March.", "financial_report"),
        ("Chemical Anchor Solutions", "Canco Fasteners · Chemical Anchor Catalogue 2", "technical_catalogue"),
        ("Receiving procedure", "Notify the quality lead.", "procedure"),
        ("Employee request form", "Please complete all required fields.", "form"),
        ("", "Dear Supplier,\nPlease send the report.\nRegards,\nQuality Team", "correspondence"),
        ("", "PO, quantities, unit price and billing are described in the attached documents.", "other"),
    ]
    for title, body, expected in samples:
        blocks = [ParsedBlock("heading", title, 1), ParsedBlock("text", body, 1)]
        assert classify_blocks(blocks)[0] == expected
    assert classify_blocks([ParsedBlock("heading", "Invoice", 1),
                            ParsedBlock("heading", "Purchase order", 1)])[0] == "other"


def test_northstar_fixture_is_not_an_invoice():
    from pathlib import Path

    from pypdfium2 import PdfDocument

    directory = Path(__file__).resolve().parents[1] / "samples" / "reconciliation"
    for filename, expected in (
        ("northstar_supply_contract.pdf", "contract"),
        ("northstar_purchase_order.pdf", "purchase_order"),
        ("northstar_supplier_invoice.pdf", "invoice"),
    ):
        with PdfDocument(directory / filename) as pdf:
            page = pdf[0]
            text_page = page.get_textpage()
            text = text_page.get_text_range()
            text_page.close()
            page.close()
        assert classify_blocks([ParsedBlock("text", text, 1)])[0] == expected
