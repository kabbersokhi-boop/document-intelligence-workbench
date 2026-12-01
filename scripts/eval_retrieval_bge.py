"""Compare BM25, dense, hybrid, and hybrid+rerank on one BGE index.

This does not call an LLM and it does not parse PDFs. The corpus is the same
source text the Helios PDFs were generated from, plus a synthetic 100-page log
and a final-page fact. Results are measured, not tuned to make hybrid win.

    python scripts/eval_retrieval_bge.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from diw.chunking import chunk_blocks
from diw.corpus import (
    INVOICE_TEXT,
    PARTS_CAL,
    PARTS_COLUMNS,
    PARTS_ENV,
    PARTS_ROWS,
    PARTS_TITLE,
    REPORT_COLUMNS,
    REPORT_FINDING,
    REPORT_NOTE,
    REPORT_ROWS,
    REPORT_TITLE,
    RUNBOOK_COLUMNS,
    RUNBOOK_ESCALATION,
    RUNBOOK_MAINTENANCE,
    RUNBOOK_ROWS,
    RUNBOOK_TITLE,
)
from diw.retrieval import (
    CrossEncoderReranker,
    HybridRetriever,
    SentenceTransformerEmbedder,
    _bm25_order,
    _dense_order,
    build_bm25,
)
from diw.textutil import markdown_table
from diw.types import ParsedBlock


def main() -> int:
    chunks = build_corpus()
    print(f"corpus_chunks={len(chunks)} source=chunked corpus text, not a Docling parse")
    embedder = SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5")
    embeddings = np.asarray(embedder.embed_documents([chunk.embed_text for chunk in chunks]), dtype=np.float32)
    bm25 = build_bm25(chunks)
    reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    questions = held_out()
    modes = {
        "bm25": lambda question: _by_index(_bm25_order(question, bm25, 5), chunks),
        "dense": lambda question: _by_index(_dense_order(embedder.embed_query(question), embeddings, 5), chunks),
        "hybrid": lambda question: HybridRetriever(k=5, candidates=24).search(
            question, chunks, embeddings, embedder, bm25, None
        ),
        "hybrid_rerank": lambda question: HybridRetriever(k=5, candidates=24).search(
            question, chunks, embeddings, embedder, bm25, reranker
        ),
    }
    for name, search in modes.items():
        search(questions[0]["question"])
        started = time.perf_counter()
        recalls = []
        reciprocal = []
        page_hits = []
        ranks = []
        for item in questions:
            hits = _as_chunks(search(item["question"]))
            relevant = _relevant(chunks, item)
            found = [chunk for chunk in hits if _is_relevant(chunk, item)]
            recalls.append(len({id(chunk) for chunk in found}) / len(relevant))
            rank = next((index + 1 for index, chunk in enumerate(hits) if _is_relevant(chunk, item)), None)
            reciprocal.append(0.0 if rank is None else 1.0 / rank)
            page_hits.append(_page_hit(hits, item))
            ranks.append(f"{item['id']}:{rank or 'miss'}")
        elapsed = time.perf_counter() - started
        print(
            f"{name}: recall@5={sum(recalls) / len(recalls):.3f} "
            f"mrr={sum(reciprocal) / len(reciprocal):.3f} "
            f"page_accuracy={sum(page_hits) / len(page_hits):.3f} "
            f"mean_latency_s={elapsed / len(questions):.4f}"
        )
        print("  ranks " + " ".join(ranks))
        for item, recall, page_hit in zip(questions, recalls, page_hits):
            if recall < 1 or not page_hit:
                print(f"  miss {item['id']} recall={recall:.2f} page_hit={page_hit}")
    return 0


def build_corpus():
    documents = [
        (
            "helios_parts_spec.pdf",
            [
                ParsedBlock("heading", PARTS_TITLE, 1, level=1),
                ParsedBlock(
                    "table",
                    "Parts",
                    page=1,
                    table_columns=PARTS_COLUMNS,
                    table_rows=PARTS_ROWS,
                    table_markdown=markdown_table(PARTS_COLUMNS, PARTS_ROWS),
                ),
                ParsedBlock("text", f"{PARTS_ENV} {PARTS_CAL}", page=2),
            ],
        ),
        ("helios_invoice_scan.pdf", [ParsedBlock("text", INVOICE_TEXT, page=1)]),
        (
            "helios_ops_runbook.pdf",
            [
                ParsedBlock("heading", RUNBOOK_TITLE, 1, level=1),
                ParsedBlock(
                    "table",
                    "Queues",
                    page=1,
                    table_columns=RUNBOOK_COLUMNS,
                    table_rows=RUNBOOK_ROWS,
                    table_markdown=markdown_table(RUNBOOK_COLUMNS, RUNBOOK_ROWS),
                ),
                ParsedBlock("text", f"{RUNBOOK_ESCALATION} {RUNBOOK_MAINTENANCE}", page=2),
            ],
        ),
        (
            "helios_q3_report.pdf",
            [
                ParsedBlock("heading", REPORT_TITLE, 1, level=1),
                ParsedBlock(
                    "table",
                    "Sites",
                    page=1,
                    table_columns=REPORT_COLUMNS,
                    table_rows=REPORT_ROWS,
                    table_markdown=markdown_table(REPORT_COLUMNS, REPORT_ROWS),
                ),
                ParsedBlock("text", f"{REPORT_FINDING} {REPORT_NOTE}", page=2),
            ],
        ),
    ]
    chunks = []
    for filename, blocks in documents:
        for chunk in chunk_blocks(blocks):
            chunk.section_path = [filename, *chunk.section_path]
            chunks.append(chunk)
    for page in range(1, 101):
        text = f"Site visit {page}. Filter pressure normal. No unscheduled parts were replaced on this visit."
        if page == 40:
            text = "Seal kit SK-12 was fitted on this visit. Unit cost 44.20 USD."
        if page == 97:
            text = "Bearing lot BL-7741 was torqued to 18.6 Nm after the sleeve replacement."
        if page == 100:
            text = "Site visit 100. Filter pressure normal."
        block = ParsedBlock("text", text, page=page)
        for chunk in chunk_blocks([ParsedBlock("heading", f"Visit {page}", page, level=1), block]):
            chunk.section_path = ["helios_maintenance_log.pdf", *chunk.section_path]
            chunks.append(chunk)
    closing = ParsedBlock("text", "Closure code ZZ-1009 confirms the final inspection.", page=4)
    for chunk in chunk_blocks([ParsedBlock("heading", "Closeout", 4, level=1), closing]):
        chunk.section_path = ["final_page_fact.pdf", *chunk.section_path]
        chunks.append(chunk)
    return chunks


def held_out():
    return [
        {
            "id": "exact_invoice",
            "question": "INV-2026-1844",
            "filename": "helios_invoice_scan.pdf",
            "page": 1,
            "needles": ["INV-2026-1844"],
        },
        {
            "id": "paraphrase_calibration",
            "question": "How frequently must the intake sensor be checked against a known weight?",
            "filename": "helios_parts_spec.pdf",
            "page": 2,
            "needles": ["90 days", "2.500"],
        },
        {
            "id": "table_face_seal",
            "question": "What is the unit cost of the HS-440-C face seal?",
            "filename": "helios_parts_spec.pdf",
            "page": 1,
            "needles": ["4.80", "HS-440-C"],
        },
        {
            "id": "table_priority",
            "question": "How long does priority support have to reach a resolution?",
            "filename": "helios_ops_runbook.pdf",
            "page": 1,
            "needles": ["4 hours"],
        },
        {
            "id": "late_torque",
            "question": "What torque was used on bearing lot BL-7741?",
            "filename": "helios_maintenance_log.pdf",
            "page": 97,
            "needles": ["18.6", "BL-7741"],
        },
        {
            "id": "late_visit_100",
            "question": "What does site visit 100 say about filter pressure?",
            "filename": "helios_maintenance_log.pdf",
            "page": 100,
            "needles": ["Site visit 100"],
        },
        {
            "id": "final_code",
            "question": "What is closure code ZZ-1009?",
            "filename": "final_page_fact.pdf",
            "page": 4,
            "needles": ["ZZ-1009"],
        },
        {
            "id": "cross_document",
            "question": "Which Northwind invoice bills the HS-440-A sensor head, and what total is due?",
            "filename": "helios_invoice_scan.pdf",
            "page": 1,
            "needles": ["INV-2026-1844", "6391.87"],
            "also": {"filename": "helios_parts_spec.pdf", "page": 1, "needles": ["HS-440-A"]},
        },
    ]


def _relevant(chunks, item):
    found = [chunk for chunk in chunks if _is_relevant(chunk, item)]
    return found or [None]


def _is_relevant(chunk, item) -> bool:
    if _matches(chunk, item["filename"], item["page"], item["needles"]):
        return True
    also = item.get("also")
    return bool(also and _matches(chunk, also["filename"], also["page"], also["needles"]))


def _matches(chunk, filename, page, needles) -> bool:
    if not chunk.section_path or chunk.section_path[0] != filename:
        return False
    if not (chunk.page_start <= page <= chunk.page_end):
        return False
    blob = chunk.text.casefold()
    return all(needle.casefold() in blob for needle in needles)


def _page_hit(hits, item) -> bool:
    for chunk in hits:
        if _matches(chunk, item["filename"], item["page"], item["needles"]):
            return True
    return False


def _by_index(indexes, chunks):
    return [chunks[index] for index in indexes]


def _as_chunks(hits):
    if not hits:
        return []
    if hasattr(hits[0], "chunk"):
        return [hit.chunk for hit in hits]
    return hits


if __name__ == "__main__":
    raise SystemExit(main())
