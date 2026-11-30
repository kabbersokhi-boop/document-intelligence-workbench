"""Section-aware chunking that keeps tables intact.

Text is packed under the current heading path. A table is its own chunk.
Oversized tables split on row boundaries and repeat the header. A table is
never turned into a prose paragraph.
"""

from __future__ import annotations

from diw.textutil import markdown_table
from diw.types import Chunk, ParsedBlock

TEXT_CHARS = 1400
TEXT_OVERLAP = 200
TABLE_CHARS = 3500


def chunk_blocks(
    blocks: list[ParsedBlock],
    *,
    text_chars: int = TEXT_CHARS,
    table_chars: int = TABLE_CHARS,
    page_boundaries: bool = False,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    section: list[tuple[int, str]] = []
    buffer: list[ParsedBlock] = []
    pending_caption = ""
    pending_caption_boxes: list[dict] = []

    def path() -> list[str]:
        return [title for _, title in section]

    def flush() -> None:
        nonlocal buffer
        if not buffer:
            return
        chunks.extend(_pack_text(buffer, path(), text_chars))
        buffer = []

    for block in blocks:
        if block.kind == "heading":
            flush()
            title = block.text.strip()
            if not title:
                continue
            level = block.level if block.level > 0 else 1
            while section and section[-1][0] >= level:
                section.pop()
            section.append((level, title))
            continue
        if block.kind == "caption":
            pending_caption = block.text.strip()
            pending_caption_boxes = list(block.boxes or [])
            continue
        if block.kind == "table":
            flush()
            caption = pending_caption or block.text.strip()
            boxes = list(block.boxes or []) + pending_caption_boxes
            pending_caption = ""
            pending_caption_boxes = []
            table_block = block if not boxes else ParsedBlock(
                block.kind,
                block.text,
                page=block.page,
                level=block.level,
                table_columns=block.table_columns,
                table_rows=block.table_rows,
                table_markdown=block.table_markdown,
                boxes=boxes,
            )
            chunks.extend(_table_chunks(table_block, path(), caption, table_chars))
            continue
        if pending_caption and block.kind in {"text", "list"}:
            block = ParsedBlock(
                block.kind,
                f"{pending_caption}\n{block.text}".strip(),
                page=block.page,
                level=block.level,
            )
            pending_caption = ""
        if block.text.strip():
            if page_boundaries and buffer and buffer[-1].page != block.page:
                flush()
            buffer.append(block)
    flush()
    if pending_caption:
        chunks.extend(
            _pack_text(
                [ParsedBlock("text", pending_caption, page=blocks[-1].page if blocks else 1)],
                path(),
                text_chars,
            )
        )

    for index, chunk in enumerate(chunks):
        chunk.chunk_id = f"c{index:03d}"
    return chunks


def _pack_text(blocks: list[ParsedBlock], section_path: list[str], limit: int) -> list[Chunk]:
    units: list[tuple[str, int, list[dict]]] = []
    for block in blocks:
        text = _render_block(block)
        boxes = list(block.boxes or [])
        page = block.page
        if len(text) <= limit:
            units.append((text, page, boxes))
            continue
        for piece in _split_long(text, limit):
            units.append((piece, page, boxes))
    built: list[Chunk] = []
    for text, page_start, page_end, boxes in _window(units, limit):
        body = text.strip()
        if not body:
            continue
        section_line = " › ".join(section_path) if section_path else "Document"
        embed = f"section: {section_line}\ntype: text\n{body}"
        built.append(
            Chunk(
                chunk_id="",
                kind="text",
                text=body,
                page_start=page_start,
                page_end=page_end,
                section_path=list(section_path),
                embed_text=embed,
                boxes=boxes or None,
            )
        )
    return built


def _render_block(block: ParsedBlock) -> str:
    text = block.text.strip()
    if block.kind == "list":
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return "\n".join(line if line.startswith("- ") else f"- {line}" for line in lines)
    return text


def _window(units: list[tuple[str, int, list[dict]]], limit: int) -> list[tuple[str, int, int, list[dict]]]:
    """Pack paragraphs. Each unit is text, page, and the boxes that produced it."""

    packed: list[tuple[str, int, int, list[dict]]] = []
    buf: list[tuple[str, int, list[dict]]] = []

    def emit() -> None:
        if not buf:
            return
        text = "\n\n".join(part for part, _, _ in buf).strip()
        boxes = _merge_boxes(box for _, _, group in buf for box in group)
        packed.append((text, buf[0][1], buf[-1][1], boxes))

    for unit in units:
        candidate = buf + [unit]
        size = sum(len(part) for part, _, _ in candidate) + 2 * (len(candidate) - 1)
        if buf and size > limit:
            emit()
            overlap = buf[-1] if len(buf[-1][0]) <= TEXT_OVERLAP else None
            buf = [overlap] if overlap else []
            if not buf or buf[0][0] != unit[0]:
                buf.append(unit)
        else:
            buf = candidate
    emit()
    return packed


def _merge_boxes(boxes) -> list[dict]:
    seen: set[tuple] = set()
    merged = []
    for box in boxes:
        key = (box.get("page"), round(float(box["x0"]), 4), round(float(box["y0"]), 4), round(float(box["x1"]), 4), round(float(box["y1"]), 4))
        if key in seen:
            continue
        seen.add(key)
        merged.append(dict(box))
    return merged


def _split_long(paragraph: str, limit: int) -> list[str]:
    sentences = _sentences(paragraph)
    if len(sentences) == 1:
        return [paragraph[i : i + limit] for i in range(0, len(paragraph), limit)]
    pieces: list[str] = []
    buf = ""
    for sentence in sentences:
        if buf and len(buf) + 1 + len(sentence) > limit:
            pieces.append(buf)
            buf = sentence
        else:
            buf = f"{buf} {sentence}".strip()
    if buf:
        pieces.append(buf)
    return pieces


def _sentences(text: str) -> list[str]:
    parts = [part.strip() for part in text.replace("\n", " ").split(". ")]
    out = []
    for part in parts:
        if not part:
            continue
        if part[-1] not in ".!?":
            part = part + "."
        out.append(part)
    return out or [text]


def _table_chunks(block: ParsedBlock, section_path: list[str], caption: str, limit: int) -> list[Chunk]:
    columns = list(block.table_columns or [])
    rows = [list(row) for row in (block.table_rows or [])]
    if not columns and block.table_markdown:
        return [_table_chunk(block.table_markdown, section_path, block.page, None, None, None, None, block.boxes)]
    if not columns and not rows:
        text = (caption or block.text or "Empty table").strip()
        return [_table_chunk(text, section_path, block.page, columns, rows, None, None, block.boxes)]

    groups = _split_rows(columns, rows, limit)
    total = len(groups)
    chunks: list[Chunk] = []
    for part_index, group in enumerate(groups, start=1):
        table = markdown_table(columns, group)
        lines = []
        if caption:
            lines.append(caption if total == 1 else f"{caption} (part {part_index} of {total})")
        lines.append(table)
        text = "\n\n".join(lines)
        chunks.append(
            _table_chunk(
                text,
                section_path,
                block.page,
                columns,
                group,
                part_index if total > 1 else None,
                total if total > 1 else None,
                block.boxes,
            )
        )
    return chunks


def _table_chunk(
    text: str,
    section_path: list[str],
    page: int,
    columns: list[str] | None,
    rows: list[list[str]] | None,
    part: int | None,
    parts: int | None,
    boxes: list[dict] | None,
) -> Chunk:
    section_line = " › ".join(section_path) if section_path else "Document"
    embed = f"section: {section_line}\ntype: table\n{text}"
    return Chunk(
        chunk_id="",
        kind="table",
        text=text,
        page_start=page,
        page_end=page,
        section_path=list(section_path),
        embed_text=embed,
        table_columns=columns,
        table_rows=rows,
        table_part=part,
        table_parts=parts,
        boxes=list(boxes) if boxes else None,
    )


def _split_rows(columns: list[str], rows: list[list[str]], limit: int) -> list[list[list[str]]]:
    if not rows:
        return [[]]
    if len(markdown_table(columns, rows)) <= limit:
        return [rows]
    groups: list[list[list[str]]] = []
    buf: list[list[str]] = []
    for row in rows:
        trial = buf + [row]
        if buf and len(markdown_table(columns, trial)) > limit:
            groups.append(buf)
            buf = [row]
        else:
            buf = trial
    if buf:
        groups.append(buf)
    return groups
