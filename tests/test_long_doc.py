from diw.generation import GenerationError, GroundedGenerator, chunk_digest, pack_digests
from diw.parsing import align_pages, sample_pages
from diw.retrieval import HashEmbedder, HybridRetriever, build_bm25
from diw.types import Chunk, ParsedBlock
from diw.workflows import decide_fields


def _chunk(page: int, text: str, kind: str = "text") -> Chunk:
    return Chunk(
        chunk_id=f"c{page:03d}",
        kind=kind,
        text=text,
        page_start=page,
        page_end=page,
        section_path=[f"Visit {page}"],
        embed_text=f"section: Visit {page}\ntype: {kind}\n{text}",
    )


def test_a_fact_on_page_97_is_retrieved_from_a_hundred_pages():
    chunks = [_chunk(page, f"Site visit {page}. Filter pressure normal.") for page in range(1, 101)]
    chunks[96] = _chunk(97, "Bearing lot BL-7741 was torqued to 18.6 Nm after the sleeve replacement.")
    chunks[39] = _chunk(40, "Seal kit SK-12 unit cost 44.20 USD.", kind="table")
    chunks[39].table_columns = ["Part", "Cost"]
    chunks[39].table_rows = [["SK-12", "44.20"]]
    embedder = HashEmbedder()
    embeddings = embedder.embed_documents([chunk.embed_text for chunk in chunks])
    hits = HybridRetriever(k=8, candidates=40).search(
        "What torque was applied to bearing lot BL-7741?",
        chunks,
        embeddings,
        embedder,
        build_bm25(chunks),
        None,
    )
    assert hits[0].chunk.page_start == 97
    assert "18.6" in hits[0].chunk.text
    table_hits = HybridRetriever(k=6, candidates=24).search(
        "seal kit SK-12 unit cost",
        chunks,
        embeddings,
        embedder,
        build_bm25(chunks),
        None,
    )
    assert any(hit.chunk.page_start == 40 and "44.20" in hit.chunk.text for hit in table_hits)


def test_summary_digest_includes_the_last_page_and_splits_batches():
    chunks = [_chunk(page, f"Reading {page} stays nominal.") for page in range(1, 61)]
    chunks[-1] = _chunk(60, "Final bearing lot BL-7741 torque 18.6 Nm.")
    assert "BL-7741" in chunk_digest(chunks[-1])
    batches = pack_digests(chunks, max_chars=2500)
    assert len(batches) > 1
    assert batches[-1][-1].page_start == 60

    class Capture:
        last_model = "fake"

        def __init__(self):
            self.prompts = []

        def complete(self, messages, **kwargs):
            self.prompts.append(messages[-1]["content"])
            if len(self.prompts) == 1:
                return "Late torque is 18.6 Nm [c060]."
            return "Combined. Late torque is 18.6 Nm [c060]."

    llm = Capture()
    result = GroundedGenerator(llm, context_chars=2500).summarise(chunks, filename="log.pdf")
    assert any("BL-7741" in prompt for prompt in llm.prompts)
    assert any(citation.chunk_id == "c060" for citation in result.citations)
    assert "pages 1–60" in result.warnings[0]
    assert any("c001" in warning and "60 chunks" in warning for warning in result.warnings)


def test_page_batch_numbers_are_shifted_back_onto_the_pdf():
    blocks = [ParsedBlock("text", "late page", page=1, boxes=[{"page": 1, "x0": 0.1}])]
    align_pages(blocks, 91, 100)
    assert blocks[0].page == 91
    assert blocks[0].boxes[0]["page"] == 91
    already = [ParsedBlock("text", "kept", page=97)]
    align_pages(already, 91, 100)
    assert already[0].page == 97
    assert sample_pages(100)[0] == 1
    assert sample_pages(100)[-1] == 100


def test_workflow_rejects_a_quote_that_is_not_in_the_chunk():
    verdict = decide_fields(
        [
            {
                "name": "torque",
                "value": "18.6 Nm",
                "citation_ids": ["c097"],
                "quote": "torqued to 18.6 Nm",
                "quote_verified": True,
                "grounded": True,
                "support_status": "supported",
            },
            {
                "name": "colour",
                "value": "blue",
                "citation_ids": ["c097"],
                "quote": "the housing is blue",
                "quote_verified": False,
                "grounded": False,
            },
        ],
        "Torque is stated [c097].",
    )
    assert verdict["decision"] == "review"
    assert [field["name"] for field in verdict["accepted_fields"]] == ["torque"]
    assert verdict["rejected_fields"][0]["reason"].startswith("The quote was not found")
    clean = decide_fields(verdict["accepted_fields"], "Torque is stated [c097].")
    assert clean["decision"] == "pass"
    empty = decide_fields(
        [{"name": "colour", "value": "blue", "citation_ids": [], "quote": "", "quote_verified": False, "grounded": False}],
        "No support.",
    )
    assert empty["decision"] == "fail"


def test_a_unique_fact_on_page_100_is_retrieved():
    chunks = [_chunk(page, f"Site visit {page}. Filter pressure normal.") for page in range(1, 101)]
    chunks[-1] = _chunk(100, "Closure code ZZ-1009 confirms the final inspection.")
    embedder = HashEmbedder()
    embeddings = embedder.embed_documents([chunk.embed_text for chunk in chunks])
    hits = HybridRetriever(k=8, candidates=40).search(
        "What is closure code ZZ-1009?",
        chunks,
        embeddings,
        embedder,
        build_bm25(chunks),
        None,
    )
    assert hits[0].chunk.page_start == 100
    assert "ZZ-1009" in hits[0].chunk.text


def test_an_interrupted_digest_is_not_a_successful_summary():
    chunks = [_chunk(page, f"Reading {page} stays nominal.") for page in range(1, 61)]

    class Boom:
        last_model = "fake"

        def __init__(self):
            self.calls = 0

        def complete(self, messages, **kwargs):
            self.calls += 1
            if self.calls >= 2:
                raise GenerationError("stopped")
            return "First batch only [c001]."

    try:
        GroundedGenerator(Boom(), context_chars=2500).summarise(chunks, filename="log.pdf")
    except GenerationError as exc:
        message = str(exc)
    else:
        raise AssertionError("summarise returned a result after a failed batch")
    assert "not a successful full-document summary" in message
    assert "batch 2 of" in message


def test_single_call_summary_labels_a_bounded_sample_and_keeps_the_final_page():
    chunks = [_chunk(page, f"Inspection {page}. Readings nominal.") for page in range(1, 101)]

    class Capture:
        single_call = True

        def __init__(self):
            self.prompts = []

        def complete(self, messages, **kwargs):
            self.prompts.append(messages[-1]["content"])
            return "Sampled overview. Inspection 100 had nominal readings [c100]."

    provider = Capture()
    result = GroundedGenerator(provider, context_chars=650).summarise(chunks, filename="log.pdf")
    assert len(provider.prompts) == 1
    source = provider.prompts[0].split("Sources:\n", 1)[1]
    assert len(source) <= 650
    assert "[c001]" in source and "[c100]" in source
    assert result.chunks_used < result.chunks_total == 100
    assert result.warnings[0].startswith("This overview uses selected passages")
    assert result.citations[0].page_start == 100
