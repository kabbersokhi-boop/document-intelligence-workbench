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

        status(f"Parsing {path.name} with Docling ({limited} page{'s' if limited != 1 else ''})")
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
                page_blocks, page_warnings, failed, figures = self._parse_pages(path, limited, status)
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
            blocks, page_warnings, failed, figures = self._parse_pages(path, limited, status)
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

    def _parse_pages(self, path: Path, pages: int, status) -> tuple[list[ParsedBlock], list[str], list[int], int]:
        blocks: list[ParsedBlock] = []
        warnings: list[str] = []
        failed: list[int] = []
        figures = 0
        for number in range(1, pages + 1):
            status(f"Parsing page {number} of {pages}")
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
        options.do_ocr = self.ocr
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
        page, _box = _provenance(item)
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
            blocks.append(_table_block(item, document, page, warnings))
            continue
        text = (getattr(item, "text", None) or "").strip()
        if not text:
            continue
        if label in _HEADING_LABELS:
            heading_level = int(level) if isinstance(level, int) and level > 0 else 1
            if label == "title":
                heading_level = 1
            blocks.append(ParsedBlock("heading", text, page=page, level=heading_level))
            continue
        if label == "caption":
            blocks.append(ParsedBlock("caption", text, page=page))
            continue
        kind = "list" if label == "list_item" else "text"
        blocks.append(ParsedBlock(kind, text, page=page))

    for table in getattr(document, "tables", []) or []:
        key = _item_key(table)
        if key in seen_tables:
            continue
        page, _box = _provenance(table)
        warnings.append("A table was found outside reading order and appended at the end.")
        blocks.append(_table_block(table, document, page or last_page, warnings))
    if figures:
        warnings.append(f"Skipped {figures} figure(s) that had no extracted text.")
    return blocks, figures


def _table_block(table, document, page: int, warnings: list[str]) -> ParsedBlock:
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


def _provenance(item) -> tuple[int | None, dict | None]:
    prov = getattr(item, "prov", None) or []
    if not prov:
        return None, None
    first = prov[0]
    page = getattr(first, "page_no", None)
    page_no = int(page) if page else None
    return page_no, None


def _force_page(blocks: list[ParsedBlock], number: int) -> None:
    pages = {block.page for block in blocks}
    if pages == {1} and number != 1:
        for block in blocks:
            block.page = number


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
