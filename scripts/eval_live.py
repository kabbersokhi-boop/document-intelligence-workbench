"""Ask the sample agreement three questions on Groq and check the cited evidence.

Uses a temporary index. Prints the model id and pass/fail. Never prints the API key.

    python scripts/eval_live.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

os.environ["DIW_DATA_DIR"] = tempfile.mkdtemp(prefix="diw-live-")
os.environ["DIW_RERANK"] = "0"

from diw.config import load_settings
from diw.demo_corpus import QUESTIONS
from diw.generation import GenerationError
from diw.pipeline import Workbench
from diw.secrets import redact


def main() -> int:
    settings = load_settings()
    if not settings.groq_api_key:
        print("GROQ_API_KEY is not set")
        return 1
    bench = Workbench(settings, reranker=None)
    record = bench.ingest(ROOT / "samples" / "services_agreement.pdf", "services_agreement.pdf", ocr=False)
    print(f"indexed {record.doc_id} chunks={len(record.chunks)} class={record.classification}")
    failed = 0
    for item in QUESTIONS:
        try:
            result = bench.ask(record.doc_id, item["question"], use_rerank=False)
        except GenerationError as exc:
            print(f"FAIL {item['id']}: {redact(str(exc), [settings.groq_api_key])}")
            failed += 1
            continue
        ok = _supported(result, item)
        print(f"{'ok' if ok else 'FAIL'} {item['id']} model={result.model} cites={[c.chunk_id for c in result.citations]}")
        if not ok:
            print(f"  answer: {result.text[:400].replace(chr(10), ' ')}")
            failed += 1
    try:
        absent = bench.ask(record.doc_id, "What is the chief executive's favourite colour?", use_rerank=False)
    except GenerationError as exc:
        print(f"FAIL absent: {exc}")
        return 1
    refused = "does not state" in absent.text.lower()
    print(f"{'ok' if refused else 'FAIL'} absent model={absent.model}")
    if not refused:
        print(f"  answer: {absent.text[:400].replace(chr(10), ' ')}")
        failed += 1
    try:
        extracted = bench.extract(record.doc_id, "Extract the fee schedule.", use_rerank=False)
    except GenerationError as exc:
        print(f"FAIL extract: {exc}")
        return 1
    rows = [row for table in extracted.tables for row in table["rows"]]
    table_ok = any("450" in " ".join(row) and "document review" in " ".join(row).casefold() for row in rows)
    print(f"{'ok' if table_ok else 'FAIL'} extract tables={len(extracted.tables)} model={extracted.model}")
    if not table_ok:
        failed += 1
    return 1 if failed else 0


def _supported(result, item) -> bool:
    fact = all(_mentions(result.text, needle) for needle in item["must_contain"])
    cited = [
        citation
        for citation in result.citations
        if citation.kind == item["kind"]
        and citation.page_start <= item["page"] <= citation.page_end
        and all(needle.casefold() in (citation.excerpt or "").casefold() for needle in item["must_contain"])
    ]
    return fact and bool(cited)


def _mentions(text: str, needle: str) -> bool:
    folded = text.casefold()
    if needle.casefold() in folded:
        return True
    if needle == "1.5%":
        return "1.5" in folded
    return False


if __name__ == "__main__":
    raise SystemExit(main())
