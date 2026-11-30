"""Docling adapter.

The rest of the system sees ParsedBlock only. Docling is imported lazily so
unit tests of chunking and retrieval do not load Torch.

Failure policy: convert the whole PDF first. If that throws, or if it yields
almost no text, convert page by page and keep going. A bad page becomes a
warning, not a failed upload.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from diw.preview import normalise_bbox
from diw.textutil import cell_str, markdown_table
from diw.types import ParsedBlock

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "4")

_SKIP_LABELS = {"page_header", "page_footer", "furniture", "picture", "chart"}
_HEADING_LABELS = {"title", "section_header"}


class DocumentParseError(Exception):
    """The file could not be read as a PDF at all."""


@dataclass
class ParseResult:
    blocks: list[ParsedBlock]
    page_count: int
    pages_failed: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    figures_skipped: int = 0


class DoclingParser:
    def __init__(self, *, ocr: bool = True, max_pages: int = 30, page_timeout_s: int = 180) -> None:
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

        warnings: list[str] = []
        limited = page_count
        if page_count > self.max_pages:
            limited = self.max_pages
            warnings.append(
                f"This PDF has {page_count} pages. Only the first {self.max_pages} were processed."
            )

        use_ocr = self.ocr
        if use_ocr and text_layer_is_rich(path, limited):
            use_ocr = False
            warnings.append(
                "This PDF has a text layer, so OCR was turned off. Image-only pages inside a mixed file can be missed."
            )
        self._active_ocr = use_ocr
        self._converter = None
        batch = 4 if use_ocr else 10
        # One converter is reused. The timeout has to cover the largest batch.
        self.page_timeout_s = (150 if use_ocr else 45) * batch

        status(f"Parsing {path.name} with Docling ({limited} page{'s' if limited != 1 else ''})")
        if limited > 12:
            warnings.append(f"Long file: parsing in batches of {batch} pages.")
            blocks, page_warnings, failed, figures = self._parse_windows(path, limited, batch, status)
            warnings.extend(page_warnings)
        else:
            try:
                result = self._convert(path, (1, limited) if limited != page_count or limited > 1 else None)
                doc_warnings: list[str] = []
                blocks, figures = blocks_from_document(result.document, doc_warnings)
                partial = _partial_warning(result)
                if partial:
                    warnings.append(partial)
                warnings.extend(doc_warnings)
                if _alphanumeric(blocks) < 40:
                    warnings.append("Full-document parse returned almost no text. Retrying page by page.")
                    page_blocks, page_warnings, failed, figures = self._parse_pages(path, 1, limited, status)
                    warnings.extend(page_warnings)
                    if _alphanumeric(page_blocks) > _alphanumeric(blocks):
                        blocks = page_blocks
                    else:
                        failed = []
                else:
                    failed = []
            except DocumentParseError:
                raise
            except Exception as exc:
                warnings.append(
                    f"Full-document parse failed ({type(exc).__name__}: {exc}). Falling back to page-level processing."
                )
                blocks, page_warnings, failed, figures = self._parse_pages(path, 1, limited, status)
                warnings.extend(page_warnings)

        warnings.extend(_difficulty_notes(blocks, limited, failed))
        if not blocks:
            warnings.append("No text or tables were extracted.")
        return ParseResult(
            blocks=blocks,
            page_count=page_count,
            pages_failed=failed,
            warnings=_unique(warnings),
            figures_skipped=figures,
        )

    def _parse_windows(
        self, path: Path, pages: int, batch: int, status
    ) -> tuple[list[ParsedBlock], list[str], list[int], int]:
        blocks: list[ParsedBlock] = []
        warnings: list[str] = []
        failed: list[int] = []
        figures = 0
        start = 1
        while start <= pages:
            end = min(pages, start + batch - 1)
            status(f"Parsing pages {start}–{end} of {pages}")
            try:
                result = self._convert(path, (start, end))
                page_warnings: list[str] = []
                window, page_figures = blocks_from_document(result.document, page_warnings)
                align_pages(window, start, end)
                if _alphanumeric(window) < 20 and (end > start):
                    raise RuntimeError("batch returned almost no text")
                figures += page_figures
                blocks.extend(window)
                for note in page_warnings:
                    warnings.append(f"Pages {start}–{end}: {note}")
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
