"""Docling adapter.

The rest of the system sees ParsedBlock only. Docling is imported lazily so
unit tests of chunking and retrieval do not load Torch.

Straightforward pages in long digital PDFs can use the PDF text layer.
Scans, tables and other layouts use bounded Docling conversion with retries
on individual pages. Each page gets an explicit reading outcome.
"""

from __future__ import annotations

import os
from contextlib import closing
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path

from diw.preview import normalise_bbox
from diw.textutil import cell_str, markdown_table
from diw.types import ParsedBlock

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "4")

_SKIP_LABELS = {"page_header", "page_footer", "furniture", "picture", "chart"}
_HEADING_LABELS = {"title", "section_header"}
_TEXT_LAYER_MIN = 40
_LARGE_IMAGE_RATIO = 0.08
_PAGE_COVERING_IMAGE_RATIO = 0.5
_LAYOUT_BATCH = 6
_OCR_BATCH = 2


class DocumentParseError(Exception):
    """The file could not be read as a PDF at all."""


class IngestionCancelled(DocumentParseError):
    """The index was cancelled before its commit point."""


def available_memory_kib() -> int | None:
    try:
        with Path("/proc/meminfo").open() as memory:
            for line in memory:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return None


@dataclass
class ParseResult:
    blocks: list[ParsedBlock]
    page_count: int
    pages_failed: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    figures_skipped: int = 0
    pages_processed: int = 0
    pages_blank: list[int] = field(default_factory=list)
    pages_ocr: list[int] = field(default_factory=list)
    page_status: dict[int, str] = field(default_factory=dict)
    page_methods: dict[int, str] = field(default_factory=dict)


class DoclingParser:
    def __init__(self, *, ocr: bool = True, max_pages: int = 500, page_timeout_s: int = 180) -> None:
        self.ocr = ocr
        self.max_pages = max_pages
        self.page_timeout_s = page_timeout_s
        self._converter = None

    def parse(self, path: Path, on_status=None) -> ParseResult:
        status = on_status or (lambda _msg: None)
        path = Path(path)
        if path.suffix.lower() != ".pdf":
            raise DocumentParseError("Only PDF files are accepted.")
        if not path.is_file():
            raise DocumentParseError(f"File not found: {path.name}")

        try:
            page_count = pdf_page_count(path)
        except Exception as exc:
            raise DocumentParseError(f"Could not open this file as a PDF ({type(exc).__name__}).") from exc
        if page_count < 1:
            raise DocumentParseError("The PDF has no pages.")

        if page_count > self.max_pages:
            raise DocumentParseError(
                f"This PDF has {page_count} pages. The workspace limit is {self.max_pages} pages. "
                "Split the PDF before uploading it."
            )

        warnings: list[str] = []
        limited = page_count
        counts = page_text_counts(path, limited)
        image_coverage = page_image_coverage(path, limited)
        image_pages = {number for number, ratio in image_coverage.items() if ratio >= _LARGE_IMAGE_RATIO}
        ocr_required = ocr_required_pages(counts, image_pages, enabled=self.ocr, page_count=limited)
        if not self.ocr:
            skipped = [
                number
                for number in range(1, limited + 1)
                if counts.get(number, 0) < _TEXT_LAYER_MIN or number in image_pages
            ]
            if skipped:
                warnings.append(
                    "OCR is off. These pages look scanned or image-backed and were not OCR'd: "
                    + _format_pages(skipped)
                    + "."
                )
        # Keep native text on pages with embedded images such as letterheads.
        # A page-covering bitmap can be a scan with only a partial text layer.
        full_ocr = {number for number in ocr_required if image_coverage.get(number, 0) >= _PAGE_COVERING_IMAGE_RATIO}
        mixed_full_ocr = sorted(number for number in full_ocr if counts.get(number, 0) >= _TEXT_LAYER_MIN)
        if mixed_full_ocr:
            warnings.append(
                "These pages have a text layer and a page-covering image, so full-page OCR still runs on them: "
                + _format_pages(mixed_full_ocr)
                + "."
            )
        status(f"Checking the layout of {limited} pages")
        digital, empty = inspect_pdf_pages(path, limited, fast=limited >= 30)
        runs = layout_runs(limited, set(ocr_required), digital.keys() | empty, full_ocr)

        blocks = [block for page_blocks in digital.values() for block in page_blocks]
        methods = {number: "PDF text layer" for number in digital}
        if digital:
            status(f"Read {len(digital)} of {limited} pages directly from the PDF text layer")
        failed: list[int] = []
        figures = 0
        completed = len(digital) + len(empty)
        # Keep one pipeline in memory. Finish each mode before switching models.
        for use_ocr, full_page, start, end in sorted(runs):
            span_label = str(start) if start == end else f"{start}–{end}"
            status(f"Reading layout · pages {span_label} · {completed} of {limited} pages checked")
            for number in range(start, end + 1):
                methods[number] = "Docling layout + OCR" if use_ocr else "Docling layout"
            self._set_ocr(use_ocr, full_page=full_page)
            span = end - start + 1
            batch = _OCR_BATCH if use_ocr else _LAYOUT_BATCH
            if span > batch:
                warnings.append(f"Pages {start}–{end}: parsing in batches of {batch} pages.")
                window, page_warnings, page_failed, page_figures = self._parse_windows(
                    path, start, end, batch, status
                )
            else:
                window, page_warnings, page_failed, page_figures = self._parse_span(path, start, end, status)
            blocks.extend(window)
            warnings.extend(page_warnings)
            failed.extend(page_failed)
            figures += page_figures
            completed += span

        status("Checking page coverage and recovering missing text where available")
        supplement_missing_layout(path, blocks, limited, warnings, skip=digital.keys() | empty)
        blocks.sort(key=lambda block: block.page)
        readable = {block.page for block in blocks if _alphanumeric([block])}
        page_status = {}
        for number in range(1, page_count + 1):
            if number in readable:
                page_status[number] = "readable"
            elif number in empty:
                page_status[number] = "blank"
            elif number > limited or (not self.ocr and counts[number] < _TEXT_LAYER_MIN and number not in failed):
                page_status[number] = "unprocessed"
            else:
                page_status[number] = "failed"
        blank = sorted(empty)
        failed = [number for number, outcome in page_status.items() if outcome == "failed"]
        warnings.append(
            f"Coverage: total={page_count} processed={limited} failed={len(failed)} "
            f"blank={len(blank)} ocr_required={len(ocr_required)}."
        )
        if failed:
            warnings.append("Failed pages: " + _format_pages(failed) + ".")
        if blank:
            warnings.append("Blank pages: " + _format_pages(blank) + ".")
        if ocr_required:
            warnings.append("OCR-required pages: " + _format_pages(ocr_required) + ".")
        warnings.extend(_difficulty_notes(blocks, limited, failed))
        if not blocks:
            warnings.append("No text or tables were extracted.")
        return ParseResult(
            blocks=blocks,
            page_count=page_count,
            pages_failed=failed,
            warnings=_unique(warnings),
            figures_skipped=figures,
            pages_processed=limited,
            pages_blank=blank,
            pages_ocr=ocr_required,
            page_status=page_status,
            page_methods=methods,
        )

    def _set_ocr(self, use_ocr: bool, *, full_page: bool = False) -> None:
        if (
            getattr(self, "_active_ocr", None) == use_ocr
            and getattr(self, "_full_page_ocr", False) == full_page
            and self._converter is not None
        ):
            return
        self._active_ocr = use_ocr
        self._full_page_ocr = full_page
        self._converter = None
        batch = _OCR_BATCH if use_ocr else _LAYOUT_BATCH
        self.page_timeout_s = (150 if use_ocr else 45) * batch

    def _parse_span(
        self, path: Path, start: int, end: int, status
    ) -> tuple[list[ParsedBlock], list[str], list[int], int]:
        warnings: list[str] = []
        # Always pass the absolute span. A bare convert() would read every
        # page, including a later scanned page that this run is not meant to OCR.
        page_range = (start, end)
        try:
            result = self._convert(path, page_range)
            doc_warnings: list[str] = []
            blocks, figures = blocks_from_document(result.document, doc_warnings)
            align_pages(blocks, start, end)
            if start == end:
                _force_page(blocks, start)
            for note in _conversion_notes(result):
                warnings.append(f"Pages {start}–{end}: {note}" if start != end else f"Page {start}: {note}")
            warnings.extend(doc_warnings)
            if _alphanumeric(blocks) < 40 and end > start:
                warnings.append(f"Pages {start}–{end} returned almost no text. Retrying page by page.")
                page_blocks, page_warnings, failed, figures = self._parse_pages(path, start, end, status)
                warnings.extend(page_warnings)
                if _alphanumeric(page_blocks) > _alphanumeric(blocks):
                    blocks = page_blocks
                else:
                    failed = []
            else:
                failed = []
            return blocks, warnings, failed, figures
        except DocumentParseError:
            raise
        except Exception as exc:
            warnings.append(
                f"Pages {start}–{end} failed ({type(exc).__name__}: {exc}). Falling back to page-level processing."
            )
            blocks, page_warnings, failed, figures = self._parse_pages(path, start, end, status)
            warnings.extend(page_warnings)
            return blocks, warnings, failed, figures

    def _parse_windows(
        self, path: Path, first: int, last: int, batch: int, status
    ) -> tuple[list[ParsedBlock], list[str], list[int], int]:
        blocks: list[ParsedBlock] = []
        warnings: list[str] = []
        failed: list[int] = []
        figures = 0
        start = first
        while start <= last:
            end = min(last, start + batch - 1)
            status(f"Parsing pages {start}–{end} of {last}")
            try:
                result = self._convert(path, (start, end))
                page_warnings: list[str] = []
                window, page_figures = blocks_from_document(result.document, page_warnings)
                align_pages(window, start, end)
                for note in _conversion_notes(result):
                    warnings.append(f"Pages {start}–{end}: {note}")
                if _alphanumeric(window) < 20 and (end > start):
                    raise RuntimeError("batch returned almost no text")
                figures += page_figures
                blocks.extend(window)
                for note in page_warnings:
                    warnings.append(f"Pages {start}–{end}: {note}")
            except IngestionCancelled:
                raise
            except Exception as exc:
                warnings.append(
                    f"Pages {start}–{end} failed as a batch ({type(exc).__name__}: {exc}). Retrying one page at a time."
                )
                page_blocks, page_warnings, page_failed, page_figures = self._parse_pages(path, start, end, status)
                blocks.extend(page_blocks)
                warnings.extend(page_warnings)
                failed.extend(page_failed)
                figures += page_figures
            start = end + 1
        return blocks, warnings, failed, figures

    def _parse_pages(
        self, path: Path, first: int, last: int, status
    ) -> tuple[list[ParsedBlock], list[str], list[int], int]:
        blocks: list[ParsedBlock] = []
        warnings: list[str] = []
        failed: list[int] = []
        figures = 0
        for number in range(first, last + 1):
            status(f"Parsing page {number} of {last}")
            try:
                result = self._convert(path, (number, number))
                page_warnings: list[str] = []
                page_blocks, page_figures = blocks_from_document(result.document, page_warnings)
                figures += page_figures
                _force_page(page_blocks, number)
                blocks.extend(page_blocks)
                for note in page_warnings:
                    warnings.append(f"Page {number}: {note}")
            except Exception as exc:
                failed.append(number)
                warnings.append(f"Page {number} could not be parsed ({type(exc).__name__}: {exc}).")
        return blocks, warnings, failed, figures

    def _convert(self, path: Path, page_range: tuple[int, int] | None):
        converter = self._converter or self._build_converter()
        self._converter = converter
        kwargs = {}
        if page_range is not None:
            kwargs["page_range"] = page_range
        try:
            return converter.convert(str(path), raises_on_error=True, **kwargs)
        except TypeError:
            if page_range is None:
                return converter.convert(str(path))
            return converter.convert(str(path), page_range=page_range)

    def _build_converter(self):
        try:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions, TableStructureOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption
        except ImportError as exc:
            raise DocumentParseError(
                "Docling is not installed. Use the project virtualenv and pip install -r requirements.txt."
            ) from exc

        options = PdfPipelineOptions()
        options.do_ocr = getattr(self, "_active_ocr", self.ocr)
        if getattr(self, "_full_page_ocr", False):
            # A text layer otherwise lets Docling skip the scanned region on that same page.
            from docling.datamodel.pipeline_options import OcrMode

            options.ocr_options.mode = OcrMode.FULL_PAGE
        options.do_table_structure = True
        table_options = TableStructureOptions(do_cell_matching=True)
        try:
            from docling.datamodel.pipeline_options import TableFormerMode

            if hasattr(table_options, "mode"):
                table_options.mode = TableFormerMode.ACCURATE
        except Exception:
            pass
        options.table_structure_options = table_options
        try:
            from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions

            options.accelerator_options = AcceleratorOptions(num_threads=4, device=AcceleratorDevice.CPU)
        except Exception:
            pass
        if hasattr(options, "document_timeout"):
            options.document_timeout = self.page_timeout_s
        return DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
        )


def pdf_page_count(path: Path) -> int:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    try:
        return len(pdf)
    finally:
        pdf.close()


def blocks_from_document(document, warnings: list[str]) -> tuple[list[ParsedBlock], int]:
    """Walk Docling's reading order and lift tables out as grids."""

    blocks: list[ParsedBlock] = []
    seen_tables: set[str] = set()
    figures = 0
    last_page = 1

    items = list(document.iterate_items())
    for item, level in items:
        label = _label(item)
        page, boxes = _provenance(item, document)
        if page:
            last_page = page
        else:
            page = last_page
        if label in {"picture", "chart"}:
            figures += 1
            continue
        if label in _SKIP_LABELS:
            continue
        if _is_table(item, label):
            key = _item_key(item)
            seen_tables.add(key)
            blocks.append(_table_block(item, document, page, warnings, boxes))
            continue
        text = (getattr(item, "text", None) or "").strip()
        if not text:
            continue
        if label in _HEADING_LABELS:
            heading_level = int(level) if isinstance(level, int) and level > 0 else 1
            if label == "title":
                heading_level = 1
            blocks.append(ParsedBlock("heading", text, page=page, level=heading_level, boxes=boxes))
            continue
        if label == "caption":
            blocks.append(ParsedBlock("caption", text, page=page, boxes=boxes))
            continue
        kind = "list" if label == "list_item" else "text"
        blocks.append(ParsedBlock(kind, text, page=page, boxes=boxes))

    for table in getattr(document, "tables", []) or []:
        key = _item_key(table)
        if key in seen_tables:
            continue
        page, boxes = _provenance(table, document)
        warnings.append("A table was found outside reading order and appended at the end.")
        blocks.append(_table_block(table, document, page or last_page, warnings, boxes))
    if figures:
        warnings.append(f"Skipped {figures} figure(s) that had no extracted text.")
    return blocks, figures


def _table_block(table, document, page: int, warnings: list[str], boxes: list[dict] | None = None) -> ParsedBlock:
    caption = _caption(table)
    columns: list[str] = []
    rows: list[list[str]] = []
    markdown = ""
    try:
        frame = table.export_to_dataframe(doc=document)
        columns = [cell_str(col) or f"col_{i + 1}" for i, col in enumerate(frame.columns)]
        rows = [[cell_str(value) for value in record] for record in frame.itertuples(index=False, name=None)]
        markdown = markdown_table(columns, rows)
    except Exception as exc:
        warnings.append(f"Table on page {page} could not be exported as a grid ({type(exc).__name__}).")
        exporter = getattr(table, "export_to_markdown", None)
        if callable(exporter):
            try:
                markdown = str(exporter(doc=document))
            except TypeError:
                markdown = str(exporter())
            except Exception:
                markdown = ""
    text = caption or "Table"
    return ParsedBlock(
        "table",
        text,
        page=page,
        table_columns=columns or None,
        table_rows=rows or None,
        table_markdown=markdown or None,
        boxes=boxes or None,
    )


def _caption(table) -> str:
    raw = getattr(table, "captions", None) or []
    parts = []
    for item in raw:
        text = getattr(item, "text", None) or str(item)
        text = text.strip()
        if text:
            parts.append(text)
    return " ".join(parts)


def _is_table(item, label: str) -> bool:
    if label == "table":
        return True
    return label == "document_index" and hasattr(item, "export_to_dataframe")


def _label(item) -> str:
    label = getattr(item, "label", "")
    value = getattr(label, "value", label)
    return str(value).lower().split(".")[-1]


def _item_key(item) -> str:
    ref = getattr(item, "self_ref", None)
    return str(ref) if ref else f"id:{id(item)}"


def _provenance(item, document) -> tuple[int | None, list[dict] | None]:
    prov = getattr(item, "prov", None) or []
    if not prov:
        return None, None
    first = prov[0]
    page = getattr(first, "page_no", None)
    page_no = int(page) if page else None
    boxes: list[dict] = []
    for entry in prov:
        entry_page = getattr(entry, "page_no", None) or page_no
        bbox = getattr(entry, "bbox", None)
        if bbox is None or not entry_page:
            continue
        size = _page_size(document, int(entry_page))
        if size is None:
            continue
        box = normalise_bbox(bbox, int(entry_page), size[0], size[1])
        if box is not None:
            boxes.append(box)
    return page_no, boxes or None


def _page_size(document, page_no: int) -> tuple[float, float] | None:
    pages = getattr(document, "pages", None) or {}
    page = pages.get(page_no) if hasattr(pages, "get") else None
    if page is None and hasattr(pages, "get"):
        page = pages.get(str(page_no))
    size = getattr(page, "size", None)
    if size is None:
        return None
    width = float(getattr(size, "width", 0) or 0)
    height = float(getattr(size, "height", 0) or 0)
    if width <= 0 or height <= 0:
        return None
    return width, height


def align_pages(blocks: list[ParsedBlock], start: int, end: int) -> None:
    """Put batch output back on the PDF's real page numbers.

    A page range sometimes comes back numbered from 1. A range that already
    uses the original page numbers is left alone.
    """

    if not blocks:
        return
    observed = [block.page for block in blocks if block.page]
    span = end - start + 1
    if not observed:
        for block in blocks:
            block.page = start
        return
    if max(observed) <= span and min(observed) >= 1 and start > 1:
        shift = start - 1
        for block in blocks:
            block.page += shift
            for box in block.boxes or []:
                if isinstance(box, dict) and "page" in box:
                    box["page"] = int(box["page"]) + shift


def ocr_required_pages(
    counts: dict[int, int], image_pages: set[int], *, enabled: bool, page_count: int
) -> list[int]:
    """Pages that need OCR. A rich text layer on another page does not clear this list."""

    if not enabled:
        return []
    required = []
    for number in range(1, page_count + 1):
        if counts.get(number, 0) < _TEXT_LAYER_MIN or number in image_pages:
            required.append(number)
    return required


def group_page_runs(page_count: int, ocr_pages: set[int]) -> list[tuple[bool, int, int]]:
    """Group consecutive pages that share the same OCR flag."""

    if page_count < 1:
        return []
    runs: list[tuple[bool, int, int]] = []
    start = 1
    current = 1 in ocr_pages
    for number in range(2, page_count + 1):
        flag = number in ocr_pages
        if flag != current:
            runs.append((current, start, number - 1))
            start = number
            current = flag
    runs.append((current, start, page_count))
    return runs


def layout_runs(
    page_count: int, ocr_pages: set[int], bypassed: set[int], full_ocr: set[int]
) -> list[tuple[bool, bool, int, int]]:
    def mode(number):
        if number in bypassed:
            return None
        return number in ocr_pages, number in full_ocr

    runs = []
    for flags, pages in groupby(range(1, page_count + 1), key=mode):
        if flags is not None:
            span = list(pages)
            runs.append((*flags, span[0], span[-1]))
    return runs


def inspect_pdf_pages(path: Path, limit: int, *, fast: bool) -> tuple[dict[int, list[ParsedBlock]], set[int]]:
    """Read clearly single-column text pages directly. Defer other layouts to Docling."""
    import pypdfium2 as pdfium
    from pypdfium2 import raw

    fast_pages = {}
    empty = set()
    with pdfium.PdfDocument(str(path)) as pdf:
        for number in range(1, limit + 1):
            with closing(pdf[number - 1]) as page:
                objects = list(page.get_objects(max_depth=1))
                if raw.FPDFPage_GetAnnotCount(page):
                    continue
                if not objects:
                    empty.add(number)
                elif fast and all(obj.type == raw.FPDF_PAGEOBJ_TEXT for obj in objects):
                    blocks = _plain_digital_blocks(page, objects, number)
                    if blocks:
                        fast_pages[number] = blocks
    return fast_pages, empty


def _plain_digital_blocks(page, objects, number: int) -> list[ParsedBlock]:
    if page.get_rotation() or len(objects) < 2 or len(objects) > 60:
        return []
    width, height = page.get_size()
    if tuple(page.get_bbox()) != (0, 0, width, height):
        return []
    if any(abs(obj.get_matrix().b) > .001 or abs(obj.get_matrix().c) > .001 for obj in objects):
        return []
    bounds = sorted((obj.get_bounds() for obj in objects), key=lambda box: -box[3])
    if any(a[1] <= b[3] for a, b in zip(bounds, bounds[1:])):
        return []
    main_left = bounds[1][0]
    centered_title = bounds[0][0] > main_left + 3 and abs((bounds[0][0] + bounds[0][2]) / 2 - width / 2) < 12
    aligned = bounds[1:] if centered_title else bounds
    if any(abs(box[0] - main_left) > 4 for box in aligned):
        return []
    with closing(page.get_textpage()) as text_page:
        lines = [line.strip() for line in text_page.get_text_bounded().splitlines() if line.strip()]
        if len(lines) != len(bounds) or any("�" in line for line in lines):
            return []
        blocks = []
        body_height = min(top - bottom for _, bottom, _, top in bounds)
        for index, (left, bottom, right, top) in enumerate(bounds):
            line = text_page.get_text_bounded(left - 1, bottom - 1, right + 1, top + 1).strip()
            # Inconsistent reading order or fragmented rows can indicate columns or a table.
            if line != lines[index] or not any(character.isalnum() for character in line):
                return []
            heading = index < len(bounds) - 1 and top - bottom > body_height * 1.25 and len(line) <= 100
            level = 1 if index == 0 and centered_title else 2
            box = {"page": number, "x0": left / width, "y0": (height - top) / height,
                   "x1": right / width, "y1": (height - bottom) / height}
            blocks.append(ParsedBlock("heading" if heading else "text", line, number, level=level, boxes=[box]))
    return blocks


def page_text_counts(path: Path, page_count: int) -> dict[int, int]:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    counts: dict[int, int] = {}
    try:
        for number in range(1, page_count + 1):
            page = pdf[number - 1]
            text_page = page.get_textpage()
            try:
                text = text_page.get_text_bounded() or ""
            finally:
                text_page.close()
                page.close()
            counts[number] = sum(character.isalnum() for character in text)
    finally:
        pdf.close()
    return counts


def page_image_coverage(path: Path, page_count: int) -> dict[int, float]:
    """Return the page area fraction of the largest bitmap on each page."""

    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    coverage: dict[int, float] = {}
    try:
        for number in range(1, page_count + 1):
            page = pdf[number - 1]
            try:
                area = float(page.get_width()) * float(page.get_height())
                if area <= 0:
                    continue
                for obj in page.get_objects(max_depth=2):
                    if type(obj).__name__ != "PdfImage":
                        continue
                    left, bottom, right, top = obj.get_bounds()
                    ratio = abs(right - left) * abs(top - bottom) / area
                    coverage[number] = max(coverage.get(number, 0), ratio)
            finally:
                page.close()
    finally:
        pdf.close()
    return coverage


def blank_pages(blocks: list[ParsedBlock], processed: int, failed: list[int]) -> list[int]:
    failed_set = set(failed)
    blank = []
    for number in range(1, processed + 1):
        if number in failed_set:
            continue
        page_blocks = [block for block in blocks if block.page == number]
        if _alphanumeric(page_blocks) == 0:
            blank.append(number)
    return blank


def supplement_missing_layout(path: Path, blocks: list[ParsedBlock], page_count: int, warnings: list[str], *, skip=()) -> None:
    """Recover text-layer lines Docling dropped.

    A grid is added only when character positions line up into columns and
    those cells are missing from the parser output. Otherwise the missing
    lines are kept as text. Neither path invents a TableFormer grid.
    """

    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    try:
        for number in range(1, page_count + 1):
            if number in skip:
                continue
            page = pdf[number - 1]
            text_page = page.get_textpage()
            try:
                raw = text_page.get_text_bounded() or ""
                missing = _missing_lines(raw, _page_blob(blocks, number))
                has_table = any(block.kind == "table" and block.page == number for block in blocks)
                if missing:
                    grid = _position_grid(text_page, missing)
                elif not has_table:
                    # Docling sometimes emits each cell as its own text line and no grid.
                    grid = _aligned_grid(text_page)
                else:
                    grid = None
                if grid is None:
                    if not missing:
                        continue
            finally:
                text_page.close()
                page.close()
            if grid is not None:
                columns, rows = grid
                if not has_table:
                    _drop_covered_text(blocks, number, columns, rows)
                blocks.append(
                    ParsedBlock(
                        "table",
                        "Recovered text-position table",
                        page=number,
                        table_columns=columns,
                        table_rows=rows,
                        table_markdown=markdown_table(columns, rows),
                    )
                )
                warnings.append(
                    f"Page {number}: Docling missed a grid that is still in the text layer. "
                    "A text-position grid was added. It is not a TableFormer result, and merged cells are not detected."
                )
                grid_tokens = set()
                for cell in [*columns, *[item for row in rows for item in row]]:
                    grid_tokens.update(_layout_tokens(cell))
                leftover = [line for line in missing if not _line_covered(line, grid_tokens)]
                if leftover:
                    blocks.append(ParsedBlock("text", "\n".join(leftover), page=number))
                    warnings.append(
                        f"Page {number}: incomplete extraction. Some text-layer lines were recovered as text, "
                        "not as a verified table grid."
                    )
                continue
            blocks.append(ParsedBlock("text", "\n".join(missing), page=number))
            warnings.append(
                f"Page {number}: incomplete extraction. Layout missed text that is still in the PDF text layer. "
                "Recovered as text, not as a verified table grid."
            )
    finally:
        pdf.close()


def _page_blob(blocks: list[ParsedBlock], page: int) -> str:
    parts = []
    for block in blocks:
        if block.page != page:
            continue
        parts.append(block.text)
        for row in block.table_rows or []:
            parts.extend(row)
        if block.table_columns:
            parts.extend(block.table_columns)
    return "\n".join(parts)


def _missing_lines(raw: str, blob: str) -> list[str]:
    blob_tokens = set(_layout_tokens(blob))
    missing = []
    for line in raw.splitlines():
        cleaned = " ".join(line.split())
        if not cleaned or cleaned.isdigit():
            continue
        tokens = [token for token in _layout_tokens(cleaned) if len(token) >= 2 or any(ch.isdigit() for ch in token)]
        if not tokens:
            continue
        found = sum(1 for token in tokens if token in blob_tokens)
        if found / len(tokens) < 0.6:
            missing.append(cleaned)
    return missing


def _layout_tokens(text: str) -> list[str]:
    import re

    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())


def _aligned_grid(text_page) -> tuple[list[str], list[list[str]]] | None:
    """A column-aligned run. Used when Docling returned no table on the page."""

    found = _best_grid(text_page)
    if found is None:
        return None
    columns, rows = found
    blob = " ".join([*columns, *[cell for row in rows for cell in row]])
    if not any(character.isdigit() for character in blob):
        return None
    return columns, rows


def _position_grid(text_page, missing_lines: list[str]) -> tuple[list[str], list[list[str]]] | None:
    missing_tokens = set()
    for line in missing_lines:
        missing_tokens.update(token for token in _layout_tokens(line) if len(token) >= 2)
    found = _best_grid(text_page)
    if found is None:
        return None
    columns, rows = found
    grid_tokens = set()
    for row in [columns, *rows]:
        for cell in row:
            grid_tokens.update(token for token in _layout_tokens(cell) if len(token) >= 2)
    # The grid has to explain the missing cells. It does not have to explain
    # the rest of the page, or a small table next to a paragraph never qualifies.
    if not missing_tokens or not grid_tokens:
        return None
    if len(grid_tokens & missing_tokens) / len(grid_tokens) < 0.5:
        return None
    return columns, rows


def _best_grid(text_page) -> tuple[list[str], list[list[str]]] | None:
    lines = _visual_lines(text_page)
    if len(lines) < 2:
        return None
    best: list[list[tuple[str, float]]] | None = None
    index = 0
    while index < len(lines):
        cells = _line_cells(lines[index])
        if len(cells) < 2:
            index += 1
            continue
        run = [cells]
        nxt = index + 1
        while nxt < len(lines):
            candidate = _line_cells(lines[nxt])
            if len(candidate) != len(cells) or not _columns_align(cells, candidate):
                break
            run.append(candidate)
            nxt += 1
        if len(run) >= 2 and (best is None or len(run) > len(best)):
            best = run
        index = max(nxt, index + 1)
    if not best:
        return None
    columns = [cell[0] for cell in best[0]]
    rows = [[cell[0] for cell in line] for line in best[1:]]
    return columns, rows


def _drop_covered_text(blocks: list[ParsedBlock], page: int, columns: list[str], rows: list[list[str]]) -> None:
    grid_tokens = set()
    for cell in [*columns, *[item for row in rows for item in row]]:
        grid_tokens.update(token for token in _layout_tokens(cell) if len(token) >= 2)
    kept = []
    for block in blocks:
        if block.page == page and block.kind in {"text", "list"} and _line_covered(block.text, grid_tokens):
            continue
        kept.append(block)
    blocks[:] = kept


def _line_covered(line: str, grid_tokens: set[str]) -> bool:
    tokens = [token for token in _layout_tokens(line) if len(token) >= 2]
    if not tokens:
        return False
    return sum(1 for token in tokens if token in grid_tokens) / len(tokens) >= 0.6


def _visual_lines(text_page) -> list[list[tuple[str, float, float, float]]]:
    count = text_page.count_chars()
    chars = []
    for index in range(count):
        character = text_page.get_text_range(index, 1)
        if not character or character in "\n\r\x00":
            continue
        left, bottom, right, _top = text_page.get_charbox(index)
        chars.append((character, float(left), float(bottom), float(right)))
    if not chars:
        return []
    chars.sort(key=lambda item: (-round(item[2], 1), item[1]))
    lines: list[list[tuple[str, float, float, float]]] = []
    current = [chars[0]]
    for item in chars[1:]:
        if abs(item[2] - current[0][2]) <= 3.5:
            current.append(item)
        else:
            lines.append(sorted(current, key=lambda char: char[1]))
            current = [item]
    lines.append(sorted(current, key=lambda char: char[1]))
    return lines


def _line_cells(line: list[tuple[str, float, float, float]]) -> list[tuple[str, float]]:
    cells: list[tuple[str, float]] = []
    buffer = line[0][0]
    start = line[0][1]
    previous_right = line[0][3]
    for character, left, _bottom, right in line[1:]:
        if left - previous_right > 12:
            text = " ".join(buffer.split())
            if text:
                cells.append((text, start))
            buffer = character
            start = left
        else:
            buffer += character
        previous_right = right
    text = " ".join(buffer.split())
    if text:
        cells.append((text, start))
    return cells


def _columns_align(left: list[tuple[str, float]], right: list[tuple[str, float]]) -> bool:
    return all(abs(a[1] - b[1]) <= 18 for a, b in zip(left, right))


def _format_pages(numbers: list[int]) -> str:
    return ", ".join(str(number) for number in numbers)


def text_layer_is_rich(path: Path, page_count: int) -> bool:
    """True when sampled pages already contain a real text layer."""

    import pypdfium2 as pdfium

    picks = sample_pages(page_count)
    pdf = pdfium.PdfDocument(str(path))
    counts: list[int] = []
    try:
        for number in picks:
            page = pdf[number - 1]
            text_page = page.get_textpage()
            try:
                text = text_page.get_text_bounded() or ""
            finally:
                text_page.close()
                page.close()
            counts.append(sum(character.isalnum() for character in text))
    finally:
        pdf.close()
    if not counts:
        return False
    counts.sort()
    return counts[len(counts) // 2] >= 80


def sample_pages(page_count: int) -> list[int]:
    if page_count <= 6:
        return list(range(1, page_count + 1))
    picks = {1, page_count, max(1, page_count // 2), max(1, page_count // 4), max(1, (3 * page_count) // 4)}
    return sorted(number for number in picks if 1 <= number <= page_count)


def _force_page(blocks: list[ParsedBlock], number: int) -> None:
    pages = {block.page for block in blocks}
    if pages == {1} and number != 1:
        for block in blocks:
            block.page = number
            for box in block.boxes or []:
                if isinstance(box, dict) and box.get("page") == 1:
                    box["page"] = number


def _partial_warning(result) -> str:
    status = str(getattr(result, "status", "") or "")
    if "PARTIAL" in status.upper():
        return "Docling reported a partial conversion. Some pages may be missing."
    return ""


def _conversion_notes(result) -> list[str]:
    """Surface a partial Docling result even when convert() did not raise."""

    notes = []
    partial = _partial_warning(result)
    if partial:
        notes.append(partial)
    errors = getattr(result, "errors", None) or []
    for err in list(errors)[:8]:
        notes.append(f"Docling reported: {err}")
    return notes


def _alphanumeric(blocks: list[ParsedBlock]) -> int:
    count = 0
    for block in blocks:
        count += sum(ch.isalnum() for ch in block.text)
        for row in block.table_rows or []:
            for cell in row:
                count += sum(ch.isalnum() for ch in cell)
    return count


def _difficulty_notes(blocks: list[ParsedBlock], pages: int, failed: list[int]) -> list[str]:
    notes = []
    if failed:
        joined = ", ".join(str(number) for number in failed)
        notes.append(f"Could not read page(s): {joined}.")
    if pages and len(failed) * 2 >= pages:
        notes.append("At least half of the processed pages failed. Treat this result as incomplete.")
    if _alphanumeric(blocks) < 40:
        notes.append(
            "Almost no text was extracted. The file may be a scan OCR could not read, "
            "or a drawing without a text layer."
        )
    return notes


def _unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out
