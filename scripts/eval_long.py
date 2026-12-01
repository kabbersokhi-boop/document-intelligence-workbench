"""Index the 100-page log and the noisy field sheet. No model calls.

Uses a temporary index and the real embedding model. Prints pass/fail.

    python scripts/eval_long.py
"""

from __future__ import annotations

import os
import resource
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

os.environ["DIW_DATA_DIR"] = tempfile.mkdtemp(prefix="diw-long-")
os.environ["DIW_RERANK"] = "0"
os.environ["DIW_MAX_PAGES"] = "120"

from diw.config import load_settings
from diw.pipeline import Workbench


def main() -> int:
    settings = load_settings()
    bench = Workbench(settings, reranker=None)
    failed = 0
    started = time.perf_counter()
    log = bench.ingest(ROOT / "samples" / "corpus" / "helios_maintenance_log.pdf", "helios_maintenance_log.pdf", ocr=False)
    index_s = time.perf_counter() - started
    pages = {chunk.page_start for chunk in log.chunks}
    print(f"log chunks={len(log.chunks)} pages_seen={min(pages)}-{max(pages)} class={log.classification}")
    print(f"log index_s={index_s:.1f} peak_rss_mb={_rss_mb():.0f}")
    for warning in log.warnings:
        if warning.startswith("Coverage:") or warning.startswith("OCR") or "incomplete" in warning.lower():
            print(f"log warning: {warning}")
    if 97 not in pages or 1 not in pages or 100 not in pages:
        print("FAIL log coverage")
        failed += 1
    torque_s, torque = _timed(bench.search, log.doc_id, "What torque was applied to bearing lot BL-7741?")
    torque_ok = any(hit.chunk.page_start == 97 and "18.6" in hit.chunk.text and "BL-7741" in hit.chunk.text for hit in torque)
    print(f"{'ok' if torque_ok else 'FAIL'} torque pages={[hit.chunk.page_start for hit in torque[:3]]} latency_s={torque_s:.3f}")
    if not torque_ok:
        failed += 1
    seal_s, seal = _timed(bench.search, log.doc_id, "What is the unit cost of seal kit SK-12?")
    seal_ok = any(hit.chunk.page_start == 40 and "44.20" in hit.chunk.text for hit in seal)
    print(f"{'ok' if seal_ok else 'FAIL'} seal pages={[hit.chunk.page_start for hit in seal[:3]]} latency_s={seal_s:.3f}")
    if not seal_ok:
        failed += 1
    visit_s, visit = _timed(bench.search, log.doc_id, "What happened on site visit 100?")
    visit_ok = any(hit.chunk.page_start == 100 and "Site visit 100" in hit.chunk.text for hit in visit)
    print(f"{'ok' if visit_ok else 'FAIL'} visit100 pages={[hit.chunk.page_start for hit in visit[:3]]} latency_s={visit_s:.3f}")
    if not visit_ok:
        failed += 1
    fact_path = ROOT / "samples" / "regression" / "final_page_fact.pdf"
    if fact_path.is_file():
        fact = bench.ingest(fact_path, "final_page_fact.pdf", ocr=False)
        fact_s, fact_hits = _timed(bench.search, fact.doc_id, "What is closure code ZZ-1009?")
        fact_ok = any("ZZ-1009" in hit.chunk.text and hit.chunk.page_start == fact.page_count for hit in fact_hits)
        print(
            f"{'ok' if fact_ok else 'FAIL'} final_fixture pages={[hit.chunk.page_start for hit in fact_hits[:3]]} "
            f"latency_s={fact_s:.3f}"
        )
        if not fact_ok:
            failed += 1
    else:
        print("FAIL final_fixture missing")
        failed += 1
    print("long-document summary was not generated. No LLM was called.")
    print(f"peak_rss_mb={_rss_mb():.0f}")
    sheet = bench.ingest(ROOT / "samples" / "corpus" / "helios_field_sheet_scan.pdf", "helios_field_sheet_scan.pdf", ocr=True)
    blob = "\n".join(chunk.text for chunk in sheet.chunks)
    print(f"sheet chunks={len(sheet.chunks)} class={sheet.classification}")
    for needle in ("0.18", "KX-9918"):
        found = needle.casefold() in blob.casefold()
        print(f"{'ok' if found else 'FAIL'} ocr {needle}")
        if not found:
            failed += 1
    return 1 if failed else 0


def _timed(fn, *args):
    started = time.perf_counter()
    result = fn(*args, use_rerank=False)
    return time.perf_counter() - started, result


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


if __name__ == "__main__":
    raise SystemExit(main())
