"""Shared records. These types are the contract between stages."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


BlockKind = Literal["heading", "text", "list", "table", "caption"]
ChunkKind = Literal["text", "table"]


@dataclass
class ParsedBlock:
    """One reading-order element from the parser, before chunking."""

    kind: BlockKind
    text: str
    page: int
    level: int = 1
    table_columns: list[str] | None = None
    table_rows: list[list[str]] | None = None
    table_markdown: str | None = None
    boxes: list[dict] | None = None


@dataclass
class Chunk:
    """Retrieval unit. Tables are never split mid-row."""

    chunk_id: str
    kind: ChunkKind
    text: str
    page_start: int
    page_end: int
    section_path: list[str]
    embed_text: str
    table_columns: list[str] | None = None
    table_rows: list[list[str]] | None = None
    table_part: int | None = None
    table_parts: int | None = None
    boxes: list[dict] | None = None

    @property
    def section_label(self) -> str:
        return " › ".join(self.section_path) if self.section_path else "Document"

    def prompt_block(self, cite_id: str | None = None, filename: str = "") -> str:
        pages = f"p.{self.page_start}" if self.page_start == self.page_end else f"p.{self.page_start}–{self.page_end}"
        part = ""
        if self.table_part and self.table_parts and self.table_parts > 1:
            part = f" | table part {self.table_part}/{self.table_parts}"
        label = cite_id or self.chunk_id
        file_bit = f" | file: {filename}" if filename else ""
        header = f"[{label}] {pages}{file_bit} | section: {self.section_label} | type: {self.kind}{part}"
        return f"{header}\n{self.text}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class DocumentRecord:
    doc_id: str
    filename: str
    sha256: str
    classification: str
    classification_reason: str
    page_count: int
    warnings: list[str]
    created_at: str
    chunks: list[Chunk]
    embed_model: str
    pages_failed: list[int] = field(default_factory=list)
    pages_processed: int | None = None
    pages_ocr: list[int] | None = None
    page_status: dict[int, str] = field(default_factory=dict)
    page_methods: dict[int, str] = field(default_factory=dict)

    classifier_version: int = 1

    @property
    def truncated(self) -> bool:
        if self.pages_processed is not None:
            return self.pages_processed < self.page_count
        return any("only the first" in warning.lower() and "were processed" in warning.lower()
                   for warning in self.warnings)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["schema"] = 1
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DocumentRecord:
        chunks = [Chunk.from_dict(item) for item in data.get("chunks", [])]
        return cls(
            doc_id=data["doc_id"],
            filename=data["filename"],
            sha256=data["sha256"],
            classification=data.get("classification", "other"),
            classification_reason=data.get("classification_reason", ""),
            page_count=int(data.get("page_count") or 0),
            warnings=list(data.get("warnings") or []),
            created_at=data.get("created_at", ""),
            chunks=chunks,
            embed_model=data.get("embed_model", ""),
            pages_failed=[int(p) for p in data.get("pages_failed") or []],
            pages_processed=data.get("pages_processed"),
            pages_ocr=data.get("pages_ocr"),
            page_status={int(page): status for page, status in (data.get("page_status") or {}).items()},
            page_methods={int(page): method for page, method in (data.get("page_methods") or {}).items()},
            classifier_version=data.get("classifier_version", 1),
        )


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense_rank: int | None
    bm25_rank: int | None
    rerank_score: float | None = None
    doc_id: str = ""
    filename: str = ""
    cite_id: str = ""


@dataclass
class Citation:
    chunk_id: str
    page_start: int
    page_end: int
    section: str
    kind: str
    excerpt: str
    table_columns: list[str] | None = None
    table_rows: list[list[str]] | None = None
    boxes: list[dict] | None = None
    doc_id: str = ""
    filename: str = ""
    cite_id: str = ""

    @classmethod
    def from_chunk(
        cls,
        chunk: Chunk,
        *,
        doc_id: str = "",
        filename: str = "",
        cite_id: str = "",
    ) -> Citation:
        excerpt = chunk.text.strip()
        if len(excerpt) > 420:
            excerpt = excerpt[:420].rstrip() + "…"
        return cls(
            chunk_id=chunk.chunk_id,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            section=chunk.section_label,
            kind=chunk.kind,
            excerpt=excerpt,
            table_columns=chunk.table_columns,
            table_rows=chunk.table_rows,
            boxes=list(chunk.boxes) if chunk.boxes else None,
            doc_id=doc_id,
            filename=filename,
            cite_id=cite_id or chunk.chunk_id,
        )
