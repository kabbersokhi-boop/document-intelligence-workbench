"""Index the Helios library and grade retrieval plus grounded answers.

Uses a temporary index and the real embedding model. Prints pass/fail.
Never prints the API key.

    python scripts/eval_corpus.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

os.environ["DIW_DATA_DIR"] = tempfile.mkdtemp(prefix="diw-corpus-")
os.environ["DIW_RERANK"] = "0"

from diw.config import load_settings
from diw.corpus import LIBRARY_QUESTIONS, PAPER_QUESTION
from diw.generation import GenerationError
from diw.pipeline import Workbench
from diw.secrets import redact

CORPUS = [
    ("helios_parts_spec.pdf", False),
    ("helios_ops_runbook.pdf", False),
    ("helios_q3_report.pdf", False),
    ("helios_invoice_scan.pdf", True),
    ("docling_technical_report.pdf", False),
]


def main() -> int:
    settings = load_settings()
    if not settings.groq_api_key:
        print("GROQ_API_KEY is not set")
        return 1
    bench = Workbench(settings, reranker=None)
    folder = ROOT / "samples" / "corpus"
    for name, scan in CORPUS:
        path = folder / name
        if not path.is_file():
            print(f"FAIL missing {path}")
            return 1
        record = bench.ingest(path, name, ocr=scan)
        print(
            f"indexed {record.filename} class={record.classification} "
            f"chunks={len(record.chunks)} pages={record.page_count}"
        )
    questions = list(LIBRARY_QUESTIONS)
    if PAPER_QUESTION:
        questions.append(PAPER_QUESTION)
    failed = 0
    for item in questions:
        hits = bench.search_library(item["question"], use_rerank=False)
        retrieved = _hit_ok(hits, item)
        print(
            f"{'ok' if retrieved else 'FAIL'} retrieve {item['id']} "
            f"top={[hit.filename for hit in hits[:3]]}"
        )
        if not retrieved:
            failed += 1
        try:
            result = bench.ask_library(item["question"], use_rerank=False)
        except GenerationError as exc:
            print(f"FAIL answer {item['id']}: {redact(str(exc), [settings.groq_api_key])}")
            failed += 1
            continue
        answered = _answer_ok(result, item)
        print(
            f"{'ok' if answered else 'FAIL'} answer {item['id']} model={result.model} "
            f"files={[citation.filename for citation in result.citations]}"
        )
        if not answered:
            print(f"  answer: {result.text[:400].replace(chr(10), ' ')}")
            failed += 1
    invoice = next(record for record in bench.list_documents() if record.filename == "helios_invoice_scan.pdf")
    try:
        payload = bench.run_workflow(invoice.doc_id, use_rerank=False)
    except GenerationError as exc:
        print(f"FAIL workflow: {redact(str(exc), [settings.groq_api_key])}")
        return 1
    workflow_ok = "6391.87" in (payload["summary"] + " " + " ".join(field["value"] for field in payload["fields"]))
    print(f"{'ok' if workflow_ok else 'FAIL'} workflow class={payload['classification']} model={payload['model']}")
    if not workflow_ok:
        failed += 1
    return 1 if failed else 0


def _mentions(text: str, needle: str) -> bool:
    folded = text.casefold()
    if needle.casefold() in folded:
        return True
    if needle.endswith("%") and needle[:-1].casefold() in folded:
        return True
    return False


def _kind_ok(actual: str, expected: str) -> bool:
    return expected in ("", "any") or actual == expected


def _hit_ok(hits, item) -> bool:
    return any(
        hit.filename == item["filename"]
        and _kind_ok(hit.chunk.kind, item["kind"])
        and all(_mentions(hit.chunk.text, needle) for needle in item["must_contain"])
        for hit in hits
    )


def _answer_ok(result, item) -> bool:
    if not all(_mentions(result.text, needle) for needle in item["must_contain"]):
        return False
    return any(
        citation.filename == item["filename"]
        and _kind_ok(citation.kind, item["kind"])
        and all(_mentions(citation.excerpt, needle) for needle in item["must_contain"])
        for citation in result.citations
    )


if __name__ == "__main__":
    raise SystemExit(main())
