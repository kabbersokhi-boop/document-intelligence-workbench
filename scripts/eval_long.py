"""Index the 100-page log and the noisy field sheet. No model calls.

Uses a temporary index and the real embedding model. Prints pass/fail.

    python scripts/eval_long.py
"""

from __future__ import annotations

import os
import sys
import tempfile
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
    log = bench.ingest(ROOT / "samples" / "corpus" / "helios_maintenance_log.pdf", "helios_maintenance_log.pdf", ocr=False)
    pages = {chunk.page_start for chunk in log.chunks}
    print(f"log chunks={len(log.chunks)} pages_seen={min(pages)}-{max(pages)} class={log.classification}")
    if 97 not in pages or 1 not in pages:
        print("FAIL log coverage")
        failed += 1
    torque = bench.search(log.doc_id, "What torque was applied to bearing lot BL-7741?", use_rerank=False)
    torque_ok = any(hit.chunk.page_start == 97 and "18.6" in hit.chunk.text and "BL-7741" in hit.chunk.text for hit in torque)
    print(f"{'ok' if torque_ok else 'FAIL'} torque pages={[hit.chunk.page_start for hit in torque[:3]]}")
    if not torque_ok:
        failed += 1
    seal = bench.search(log.doc_id, "What is the unit cost of seal kit SK-12?", use_rerank=False)
    seal_ok = any("44.20" in hit.chunk.text for hit in seal)
    print(f"{'ok' if seal_ok else 'FAIL'} seal pages={[hit.chunk.page_start for hit in seal[:3]]}")
    if not seal_ok:
        failed += 1
    sheet = bench.ingest(ROOT / "samples" / "corpus" / "helios_field_sheet_scan.pdf", "helios_field_sheet_scan.pdf", ocr=True)
    blob = "\n".join(chunk.text for chunk in sheet.chunks)
    print(f"sheet chunks={len(sheet.chunks)} class={sheet.classification}")
    for needle in ("0.18", "KX-9918"):
        found = needle.casefold() in blob.casefold()
        print(f"{'ok' if found else 'FAIL'} ocr {needle}")
        if not found:
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
