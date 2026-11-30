from diw.chunking import chunk_blocks
from diw.demo_corpus import QUESTIONS, agreement_blocks
from diw.retrieval import HashEmbedder, HybridRetriever, build_bm25


def test_hybrid_retrieval_finds_table_cells_and_clauses():
    chunks = chunk_blocks(agreement_blocks())
    embedder = HashEmbedder()
    embeddings = embedder.embed_documents([chunk.embed_text for chunk in chunks])
    bm25 = build_bm25(chunks)
    retriever = HybridRetriever(k=6)
    for item in QUESTIONS:
        hits = retriever.search(item["question"], chunks, embeddings, embedder, bm25, None)
        assert hits, item["id"]
        matched = [
            hit
            for hit in hits
            if all(needle.casefold() in hit.chunk.text.casefold() for needle in item["must_contain"])
            and hit.chunk.kind == item["kind"]
            and hit.chunk.page_start <= item["page"] <= hit.chunk.page_end
        ]
        assert matched, item["id"]


def test_bm25_rank_is_recorded_for_a_rare_token():
    chunks = chunk_blocks(agreement_blocks())
    embedder = HashEmbedder()
    embeddings = embedder.embed_documents([chunk.embed_text for chunk in chunks])
    hits = HybridRetriever(k=4).search(
        "1.5% overdue",
        chunks,
        embeddings,
        embedder,
        build_bm25(chunks),
        None,
    )
    assert hits[0].chunk.kind == "text"
    assert "1.5%" in hits[0].chunk.text
    assert hits[0].bm25_rank == 1


def test_reranker_reorders_the_fused_list():
    chunks = chunk_blocks(agreement_blocks())
    embedder = HashEmbedder()
    embeddings = embedder.embed_documents([chunk.embed_text for chunk in chunks])

    class PreferTermination:
        def rerank(self, query, selected):
            return [10.0 if "30 days" in chunk.text else 0.1 for chunk in selected]

    hits = HybridRetriever(k=3).search(
        "monthly fee for document review",
        chunks,
        embeddings,
        embedder,
        build_bm25(chunks),
        PreferTermination(),
    )
    assert "30 days" in hits[0].chunk.text
    assert hits[0].rerank_score == 10.0
