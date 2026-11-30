"""Quick local check: imports, sample retrieval, and whether a Groq key is present.

Run: python -m diw.doctor
The key itself is never printed.
"""

from __future__ import annotations

import sys

from diw.chunking import chunk_blocks
from diw.config import load_settings
from diw.demo_corpus import QUESTIONS, agreement_blocks
from diw.retrieval import HashEmbedder, build_bm25
from diw.retrieval import HybridRetriever


def main() -> int:
    settings = load_settings()
    print(f"provider: {settings.llm_provider}")
    configured = bool(settings.cursor_api_key and settings.cursor_agent_id and settings.cursor_environment_id)
    print(f"cursor composer configured: {configured}")
    print(f"cursor inheritance reviewed: {settings.cursor_inheritance_reviewed}")
    print(f"groq model: {settings.groq_model}")
    print(f"groq fallbacks: {', '.join(settings.groq_fallbacks)}")
    print(f"groq key set: {bool(settings.groq_api_key)}")
    print(f"embed model: {settings.embed_model}")
    print(f"rerank: {settings.rerank}")
    chunks = chunk_blocks(agreement_blocks())
    embedder = HashEmbedder()
    embeddings = embedder.embed_documents([chunk.embed_text for chunk in chunks])
    bm25 = build_bm25(chunks)
    retriever = HybridRetriever(k=6)
    failed = 0
    for item in QUESTIONS:
        hits = retriever.search(item["question"], chunks, embeddings, embedder, bm25, None)
        ok = _hit(hits, item)
        print(f"retrieval {item['id']}: {'ok' if ok else 'MISS'}")
        if not ok:
            failed += 1
    try:
        import docling  # noqa: F401

        print(f"docling: {docling.__version__}")
    except Exception as exc:
        print(f"docling import failed: {type(exc).__name__}: {exc}")
    return 1 if failed else 0


def _hit(hits, item) -> bool:
    for hit in hits:
        blob = hit.chunk.text.casefold()
        if all(needle.casefold() in blob for needle in item["must_contain"]):
            if hit.chunk.page_start <= item["page"] <= hit.chunk.page_end and hit.chunk.kind == item["kind"]:
                return True
    return False


if __name__ == "__main__":
    sys.exit(main())
