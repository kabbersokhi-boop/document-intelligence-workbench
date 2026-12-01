"""Parse the small regression PDFs once with Docling. No LLM and no BGE.

Prints what the parser actually returned. A miss is a failure of this script
only when a scanned needle is absent or a page number is wrong. A one-row or
merged table that Docling still misses is printed as an incomplete extraction
when that warning is present, and as a hard failure when the miss is silent.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from diw.parsing import DoclingParser

OUT = ROOT / "samples" / "regression" / "last_run.json"


def main() -> int:
    parser = DoclingParser(ocr=True, max_pages=30)
    reports = []
    failed = 0
    reports.append(_seal(parser))
    reports.append(_seal(parser, "seal_kit_plain.pdf", "seal_kit_plain"))
    reports.append(_merged(parser))
    reports.append(_multipage(parser))
    reports.append(_batched(parser))
    reports.append(_final(parser))
    reports.append(_digital(parser))
    reports.append(_mixed(parser))
    reports.append(_alongside(parser))
    for report in reports:
        print(
            f"{report['id']}: {report['status']} pages_ocr={report.get('pages_ocr')} "
            f"failed={report.get('pages_failed')} blank={report.get('pages_blank')}"
        )
        for line in report.get("notes", []):
            print(f"  {line}")
        if report["status"] == "FAIL":
            failed += 1
    OUT.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    return 1 if failed else 0


def _parse(parser: DoclingParser, name: str):
    return parser.parse(ROOT / "samples" / "regression" / name)


def _seal(parser: DoclingParser, filename: str = "seal_kit_onerow.pdf", report_id: str = "seal_kit_onerow") -> dict:
    parsed = _parse(parser, filename)
    tables = [block for block in parsed.blocks if block.kind == "table"]
    cell_rows = []
    for block in tables:
        for row in block.table_rows or []:
            joined = " | ".join(row)
            if "SK-12" in joined and "44.20" in joined:
                cell_rows.append(joined)
    warnings = " ".join(parsed.warnings)
    notes = [f"tables={len(tables)} cell_rows={cell_rows}"]
    notes.extend(parsed.warnings[:8])
    if cell_rows and "text-position grid" in warnings:
        status = "secondary_grid"
    elif cell_rows:
        status = "docling_table"
    elif "incomplete extraction" in warnings or "not a verified table grid" in warnings:
        status = "incomplete_warning"
        notes.append("Docling did not return a verified SK-12 / 44.20 cell row.")
    else:
        status = "FAIL"
        notes.append("The one-row table was missed and no incomplete-extraction warning was recorded.")
    return _base(report_id, parsed, status, notes)


def _merged(parser: DoclingParser) -> dict:
    parsed = _parse(parser, "merged_cells.pdf")
    blob = _blob(parsed)
    tables = [block for block in parsed.blocks if block.kind == "table"]
    notes = [f"tables={len(tables)}", f"needle_present={'MERGE-SPAN-44' in blob}"]
    for block in tables:
        notes.append("grid=" + " || ".join(" | ".join(row) for row in (block.table_rows or [])[:4]))
    notes.extend(parsed.warnings[:6])
    if "MERGE-SPAN-44" not in blob and "incomplete extraction" not in " ".join(parsed.warnings):
        status = "FAIL"
    else:
        status = "recorded"
    return _base("merged_cells", parsed, status, notes)


def _multipage(parser: DoclingParser) -> dict:
    parsed = _parse(parser, "multipage_table.pdf")
    head_pages = sorted({block.page for block in parsed.blocks if "HEAD-ROW-01" in _block_text(block)})
    tail_pages = sorted({block.page for block in parsed.blocks if "TAIL-ROW-77" in _block_text(block)})
    notes = [f"head_pages={head_pages}", f"tail_pages={tail_pages}"]
    notes.extend(parsed.warnings[:6])
    status = "recorded"
    if not head_pages or not tail_pages:
        if any("incomplete extraction" in warning for warning in parsed.warnings):
            notes.append("A marker is missing from the blocks and an incomplete warning was recorded.")
        else:
            status = "FAIL"
    elif head_pages == tail_pages:
        notes.append("Both markers landed on the same page. The table may not have split.")
    return _base("multipage_table", parsed, status, notes)


def _batched(parser: DoclingParser) -> dict:
    parsed = _parse(parser, "batched_pages.pdf")
    page1 = any(block.page == 1 and "BATCH-PAGE-01" in _block_text(block) for block in parsed.blocks)
    page16 = any(block.page == 16 and "BATCH-PAGE-16" in _block_text(block) for block in parsed.blocks)
    boxed = [
        block.page
        for block in parsed.blocks
        if block.boxes and any(isinstance(box, dict) and box.get("page") == block.page for box in block.boxes)
    ]
    notes = [f"page1={page1}", f"page16={page16}", f"boxed_pages={sorted(set(boxed))[:8]}"]
    status = "ok" if page1 and page16 else "FAIL"
    return _base("batched_pages", parsed, status, notes)


def _final(parser: DoclingParser) -> dict:
    parsed = _parse(parser, "final_page_fact.pdf")
    pages = sorted({block.page for block in parsed.blocks if "ZZ-1009" in _block_text(block)})
    notes = [f"zz_pages={pages}", f"page_count={parsed.page_count}"]
    status = "ok" if pages == [parsed.page_count] else "FAIL"
    return _base("final_page_fact", parsed, status, notes)


def _digital(parser: DoclingParser) -> dict:
    parsed = _parse(parser, "digital_only.pdf")
    present = any("DIGI-100" in _block_text(block) for block in parsed.blocks)
    notes = [f"needle={present}", f"ocr={parsed.pages_ocr}"]
    status = "ok" if present and parsed.pages_ocr == [] else "FAIL"
    return _base("digital_only", parsed, status, notes)


def _mixed(parser: DoclingParser) -> dict:
    parsed = _parse(parser, "mixed_digital_scan.pdf")
    digital = any(block.page == 1 and "DIGI-PAGE-1" in _block_text(block) for block in parsed.blocks)
    scanned = any(block.page == 2 and "SCAN-PAGE-2" in _block_text(block) for block in parsed.blocks)
    notes = [f"digital_page1={digital}", f"scan_page2={scanned}", f"ocr={parsed.pages_ocr}"]
    status = "ok" if digital and scanned and 2 in parsed.pages_ocr and 1 not in parsed.pages_ocr else "FAIL"
    if not scanned:
        notes.append("OCR did not recover SCAN-PAGE-2. This is a real miss, not a warning-only result.")
    return _base("mixed_digital_scan", parsed, status, notes)


def _alongside(parser: DoclingParser) -> dict:
    parsed = _parse(parser, "digital_plus_scan_region.pdf")
    digital = any("real text layer" in _block_text(block).lower() or "digital sentence" in _block_text(block).lower() for block in parsed.blocks)
    image = any("MIX-IMG-77" in _block_text(block) for block in parsed.blocks)
    notes = [f"digital_text={digital}", f"image_needle={image}", f"ocr={parsed.pages_ocr}"]
    notes.extend(parsed.warnings[:6])
    status = "ok" if digital and image and parsed.pages_ocr == [1] else "FAIL"
    return _base("digital_plus_scan_region", parsed, status, notes)


def _base(name: str, parsed, status: str, notes: list[str]) -> dict:
    return {
        "id": name,
        "status": status,
        "page_count": parsed.page_count,
        "pages_processed": parsed.pages_processed,
        "pages_failed": parsed.pages_failed,
        "pages_blank": parsed.pages_blank,
        "pages_ocr": parsed.pages_ocr,
        "figures_skipped": parsed.figures_skipped,
        "notes": notes,
        "warnings": parsed.warnings,
    }


def _block_text(block) -> str:
    parts = [block.text]
    parts.extend(block.table_columns or [])
    for row in block.table_rows or []:
        parts.extend(row)
    return "\n".join(parts)


def _blob(parsed) -> str:
    return "\n".join(_block_text(block) for block in parsed.blocks)


if __name__ == "__main__":
    raise SystemExit(main())
