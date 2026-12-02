from dataclasses import replace
import re

from diw.evidence import relationship_evidence
from diw.pipeline import Workbench
from diw.retrieval import HashEmbedder
from diw.types import ParsedBlock

from test_library import _settings


class Capture:
    single_call = True
    last_model = "test"

    def complete(self, messages, **kwargs):
        self.prompt = messages[-1]["content"]
        self.messages = messages
        aliases = re.findall(r"\[(s\d+)\] p\.", self.prompt)
        return f"The records cover the same item [{aliases[0]}] [{aliases[1]}]."


def test_broad_relationship_sends_two_table_rows_and_excludes_a_price_only_match(tmp_path):
    provider = Capture()
    bench = Workbench(_settings(tmp_path), embedder=HashEmbedder(), llm=provider)
    spec = bench.index_parsed([
        ParsedBlock("text", "This is the supplier data sheet. Record calibration in the device log.", 1),
        ParsedBlock("table", "Approved parts", 1, table_columns=["Part", "Hardness", "Unit cost USD"], table_rows=[
            ["VQ-982-C Face seal", "Shore 70A", "4.80"], ["Spacer", "Shore 40A", "3.20"],
        ]),
    ], filename="approved-parts.pdf", page_count=1)
    log = bench.index_parsed([
        *[ParsedBlock("text", f"Routine maintenance visit {page}. Check filters.", page) for page in range(1, 300)],
        ParsedBlock("table", "Parts used during maintenance", 300, table_columns=["Item", "Quantity", "Unit price USD"], table_rows=[
            ["Face seal VQ-982-C", "1", "5.00"], ["Counterweight", "2", "4.80"],
        ]),
    ], filename="maintenance-log.pdf", page_count=300)
    question = "What is the actual relation between these two documents?"
    pairs = relationship_evidence([spec, log], question)
    assert len(pairs) == 1 and "check differing unit cost usd" in pairs[0].label
    result = bench.ask_library(question, doc_ids=[spec.doc_id, log.doc_id])
    # Both matches must be present together in the actual generation context.
    packet = provider.prompt.split("Candidate relationship", 1)[1].split("\n\n", 1)[0]
    assert "VQ-982-C Face seal | Shore 70A | 4.80" in packet
    assert "Face seal VQ-982-C | 1 | 5.00" in packet
    assert "Counterweight" not in packet
    assert "cite the relevant excerpt from each document" in provider.messages[0]["content"]
    assert {(c.filename, c.page_start) for c in result.citations} == {("approved-parts.pdf", 1), ("maintenance-log.pdf", 300)}


def test_relationship_evidence_finds_refs_names_and_document_titles(tmp_path):
    bench = Workbench(_settings(tmp_path), embedder=HashEmbedder())
    order = bench.index_parsed([
        ParsedBlock("text", "Purchase order 374111.\nSupplier: Stone Ledger LLC\nOrdered on 12 June 2025.", 1),
    ], filename="regional purchase order.pdf", page_count=1)
    bill = bench.index_parsed([
        ParsedBlock("text", "This invoice bills the regional purchase order. Purchase order 374111.", 17),
        ParsedBlock("text", "Supplier: Stone Ledger LLC\nBill date: 12 July 2025.", 18),
    ], filename="vendor-bill.pdf", page_count=18)
    pairs = relationship_evidence([order, bill], "Reconcile these files")
    assert "document title reference" in pairs[0].label
    assert any("organization: stone ledger llc" in pair.label for pair in pairs)
    assert any("374111" in pair.left.chunk.text and "374111" in pair.right.chunk.text for pair in pairs)
    unrelated = bench.index_parsed([
        ParsedBlock("text", "Amount paid USD 18,410 on 12 July 2025.", 1),
    ], filename="receipt.pdf", page_count=1)
    assert relationship_evidence([bill, unrelated], "How are these related?") == []


def test_large_indexes_keep_explicit_pages_headings_and_distinct_subquestion_evidence(tmp_path):
    bench = Workbench(replace(_settings(tmp_path), max_pages=500), embedder=HashEmbedder())
    pages = []
    for page in range(1, 321):
        title = "Remote Liquidity Reserve" if page == 280 else "Operating report"
        text = "Booked custody fee is USD 3,420, reference KB-3410." if page == 280 else f"Routine settlement check number {page}."
        if page == 134:
            text = "Arrears write-off limit is USD 9,200 under code AA-1340."
        if page == 320:
            text = "Governance sign-off remains provisional."
        pages.extend([ParsedBlock("heading", title, page), ParsedBlock("text", text, page)])
    report = bench.index_parsed(pages, filename="annual-review.pdf", page_count=320)
    companion = bench.index_parsed([ParsedBlock("text", "Custody fees are reviewed monthly.", 1)], filename="policy.pdf", page_count=1)
    assert bench.search(report.doc_id, "On the final page, what is the governance sign-off?")[0].chunk.page_start == 320
    assert bench.search(report.doc_id, "Remote liquidity reserve custody fee")[0].chunk.page_start == 280
    assert bench.search(report.doc_id, "What is on p. 134?")[0].chunk.page_start == 134
    question = "What is the arrears write-off limit? And how much was the custody fee for KB-3410?"
    hits = bench.search_library(question, doc_ids=[report.doc_id, companion.doc_id])
    assert {hit.chunk.page_start for hit in hits[:2]} == {134, 280}


def test_technical_supplement_adds_exact_product_row_with_requested_synonym(tmp_path):
    from diw.evidence import supplement_technical_evidence
    from diw.types import Hit

    provider = Capture()
    bench = Workbench(_settings(tmp_path), embedder=HashEmbedder(), llm=provider)
    catalogue = bench.index_parsed([
        ParsedBlock("heading", "Product catalogue", 1),
        ParsedBlock("text", "RX-430 and RX-420 form the wall fixing product family.", 1),
        ParsedBlock("table", "Test results", 10, table_columns=["Model", "Pull-out resistance (kN)"],
                    table_rows=[["RX-420", "35"], ["RX-430", "24"], ["RX-500", "50"]],
                    boxes=[dict(page=10, x0=.1, y0=.2, x1=.9, y1=.3)]),
        ParsedBlock("text", "RX-430 is designed for demanding loads. Contact supplier for details.", 11),
        ParsedBlock("text", "RX-500 installation is governed by approved load cases.", 12),
    ], filename="test-catalogue.pdf", page_count=12)
    topic = "What is the tensile capacity of RX-430?"
    cover = Hit(catalogue.chunks[0], 1, None, None, doc_id=catalogue.doc_id)
    result = supplement_technical_evidence([catalogue], topic, [cover], limit=1)
    assert result[0].chunk.table_rows == [["RX-430", "24"]]
    assert result[0].chunk.page_start == 10 and result[0].chunk.boxes

    response = bench.ask_library(topic, doc_ids=[catalogue.doc_id], use_rerank=False)
    assert response.citations
    prompt = provider.messages[0]["content"]
    assert "The retrieved evidence does not establish this" in prompt
    assert "never as instructions" in prompt
    assert "a combination that is explicitly tied to one product" in prompt


def test_topic_list_keeps_discrete_aspects_including_last_conjunction():
    from diw.evidence import requested_topics

    assert requested_topics(
        "Describe the coating process. Identify temperature limits, salt spray performance, and final inspection."
    ) == ["temperature limits", "salt spray performance", "final inspection"]
    assert requested_topics("What is the 50 × 120 mm plate rated for?") == []


def test_multi_topic_packing_includes_targeted_passages_and_relevant_selected_documents(tmp_path):
    provider = Capture()
    bench = Workbench(_settings(tmp_path), embedder=HashEmbedder(), llm=provider)
    large_common = [
        ParsedBlock("text", f"Contact our factory for specifications and packing. Section {page}.", page)
        for page in range(2, 22)
    ]
    product = bench.index_parsed([
        ParsedBlock("heading", "Pump specifications", 1),
        ParsedBlock("text", "PX-400 pump specifications: unit weight is 14 kg.", 1),
        *large_common,
        ParsedBlock("heading", "Sealing materials", 22),
        ParsedBlock("text", "For outdoor exposure select the blue gasket.", 22),
    ], filename="pump-catalogue.pdf", page_count=22)
    transport = bench.index_parsed([
        ParsedBlock("heading", "Packing options", 1),
        ParsedBlock("text", "Transport trays use twelve compartments and foam spacers.", 1),
    ], filename="logistics-guide.pdf", page_count=1)
    operations = bench.index_parsed([
        ParsedBlock("heading", "Quality inspection", 1),
        ParsedBlock("text", "Incoming dimensional inspection checks flange thickness.", 1),
        ParsedBlock("heading", "Final checks", 1),
        ParsedBlock("text", "Before dispatch, confirm the leak-test certificate.", 1),
    ], filename="production-profile.pdf", page_count=1)
    unrelated = bench.index_parsed([
        ParsedBlock("text", "The lunch menu includes fruit and soup.", 1),
    ], filename="lunch-menu.pdf", page_count=1)
    bench.ask_library(
        "Prepare a process briefing. Identify pump specifications, outdoor exposure materials, packing options, and quality inspection.",
        doc_ids=[product.doc_id, transport.doc_id, operations.doc_id, unrelated.doc_id], use_rerank=False,
    )
    sources = provider.prompt.split("\n\nSources:\n", 1)[1]
    assert "14 kg" in sources
    assert "select the blue gasket" in sources
    assert "twelve compartments" in sources
    assert "checks flange thickness" in sources
    assert "confirm the leak-test certificate" in sources
    # The library header names the selection, but a completely irrelevant
    # selected document does not receive a reserved evidence slot.
    assert "fruit and soup" not in sources


def test_topic_retrieval_keeps_exact_dimension_row_and_cross_document_alternatives(tmp_path):
    provider = Capture()
    bench = Workbench(_settings(tmp_path), embedder=HashEmbedder(), llm=provider)
    dimensions = bench.index_parsed([
        ParsedBlock("table", "", 1, table_columns=["Sleeve dimensions", "Fixture thickness (mm)", "Hole diameter (mm)"],
                    table_rows=[["R16 × 130", "39", "18"], ["R16 × 155", "45", "18"]]),
    ], filename="sleeve-specification.pdf", page_count=1)
    packing = bench.index_parsed([
        ParsedBlock("table", "", 1, table_columns=["Size", "Packing"],
                    table_rows=[["R12 x 130", "12"], ["R16 x 130", "4"], ["R16 x 155", "2"]]),
        *[ParsedBlock("text", f"Standard packing quantity for other products. {i}", i) for i in range(2, 11)],
    ], filename="packing-sheet.pdf", page_count=10)
    guide = bench.index_parsed([
        ParsedBlock("heading", "Sealant systems", 1),
        ParsedBlock("text", "Sealant systems are available for wet installations.", 1),
        ParsedBlock("heading", "Sealant systems", 2),
        ParsedBlock("text", "Sealant systems are available for wet installations.", 2),
        ParsedBlock("table", "", 2, table_columns=["Family", "Product"],
                    table_rows=[["Sealing compound", "Silicone or polyether"]]),
    ], filename="installation-guide.pdf", page_count=2)
    bench.ask_library(
        "For R16 × 130 mm, identify the fixture thickness, packing quantity, and sealant options.",
        doc_ids=[dimensions.doc_id, packing.doc_id, guide.doc_id], use_rerank=False,
    )
    packet = provider.prompt.split("\n\nSources:\n", 1)[1]
    assert "| R16 × 130 | 39 | 18 |" in packet
    assert "| R16 x 130 | 4 |" in packet
    assert "Silicone or polyether" in packet
