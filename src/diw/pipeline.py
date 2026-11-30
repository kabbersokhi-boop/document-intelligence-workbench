"""Ingest: parse, classify, chunk, embed, persist.

Search and generation stay outside this class's parsing path so a missing
API key still lets you index a document and inspect chunks.
"""

from __future__ import annotations

import hashlib
import shutil
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np

from diw.chunking import chunk_blocks
from diw.classify import classify_blocks
from diw.config import Settings, load_settings
from diw.generation import GenerationError, GroundedGenerator, build_llm
from diw.parsing import DoclingParser, DocumentParseError, ParseResult
from diw.retrieval import CrossEncoderReranker, HybridRetriever, SentenceTransformerEmbedder, fuse_keyed
from diw.store import DocumentIndex, Workspace
from diw.textutil import tokenize
from diw.types import Chunk, DocumentRecord, ParsedBlock
from diw.followup import expand_followup
from diw.workflows import decide_fields, instruction_for


class Workbench:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        parser: DoclingParser | None = None,
        embedder=None,
        reranker=None,
        llm=None,
    ) -> None:
        self.settings = settings or load_settings()
        self.settings.upload_dir.mkdir(parents=True, exist_ok=True)
        self.workspace = Workspace(self.settings.index_dir)
        self.parser = parser or DoclingParser(ocr=self.settings.ocr, max_pages=self.settings.max_pages)
        self.embedder = embedder if embedder is not None else SentenceTransformerEmbedder(self.settings.embed_model)
        if reranker is not None:
            self.reranker = reranker
        elif self.settings.rerank:
            self.reranker = CrossEncoderReranker(self.settings.rerank_model)
        else:
            self.reranker = None
        self._llm = llm
        self.indexes: dict[str, DocumentIndex] = {}
        for index in self.workspace.load_all():
            self.indexes[index.record.doc_id] = index

    def ingest(self, path: Path, filename: str, on_status=None, ocr: bool | None = None) -> DocumentRecord:
        status = on_status or (lambda _message: None)
        path = Path(path)
        data = path.read_bytes()
        limit = self.settings.max_upload_mb * 1024 * 1024
        if len(data) > limit:
            raise DocumentParseError(
                f"This file is larger than {self.settings.max_upload_mb} MB. Split it, or raise DIW_MAX_UPLOAD_MB."
            )
        digest = hashlib.sha256(data).hexdigest()
        existing = self.workspace.find_sha(digest)
        if existing is not None:
            status("This file is already indexed.")
            if existing.doc_id not in self.indexes:
                self.indexes[existing.doc_id] = self.workspace.load(existing.doc_id)
            return existing

        parser = self.parser
        if ocr is not None and ocr != getattr(self.parser, "ocr", ocr):
            parser = DoclingParser(ocr=ocr, max_pages=self.settings.max_pages)
        parsed = parser.parse(path, on_status=status)
        doc_id = uuid4().hex[:12]
        target = self.settings.upload_dir / f"{doc_id}.pdf"
        shutil.copyfile(path, target)
        return self._index_parsed(
            parsed,
            doc_id=doc_id,
            filename=Path(filename).name,
            digest=digest,
            on_status=status,
        )

    def index_parsed(
        self,
        blocks: list[ParsedBlock],
        *,
        filename: str,
        page_count: int,
        warnings: list[str] | None = None,
        pages_failed: list[int] | None = None,
        sha256: str = "",
        on_status=None,
    ) -> DocumentRecord:
        """Index parser output directly. Tests use this to skip Docling."""

        parsed = ParseResult(
            blocks=blocks,
            page_count=page_count,
            pages_failed=list(pages_failed or []),
            warnings=list(warnings or []),
        )
        return self._index_parsed(
            parsed,
            doc_id=uuid4().hex[:12],
            filename=filename,
            digest=sha256 or uuid4().hex,
            on_status=on_status,
        )

    def _index_parsed(self, parsed: ParseResult, *, doc_id: str, filename: str, digest: str, on_status) -> DocumentRecord:
        status = on_status or (lambda _message: None)
        status("Classifying and chunking")
        label, reason = classify_blocks(parsed.blocks)
        chunks = chunk_blocks(parsed.blocks)
        status(f"Embedding {len(chunks)} chunk{'s' if len(chunks) != 1 else ''}")
        embeddings = _embed_batched(self.embedder, [chunk.embed_text for chunk in chunks], status)
        record = DocumentRecord(
            doc_id=doc_id,
            filename=filename,
            sha256=digest,
            classification=label,
            classification_reason=reason,
            page_count=parsed.page_count,
            warnings=list(parsed.warnings),
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            chunks=chunks,
            embed_model=getattr(self.embedder, "model_name", "custom"),
            pages_failed=list(parsed.pages_failed),
        )
        self.workspace.save(record, embeddings)
        self.indexes[doc_id] = self.workspace.load(doc_id)
        status("Index ready")
        return record

    def list_documents(self) -> list[DocumentRecord]:
        return [self.indexes[key].record for key in self.indexes]

    def get(self, doc_id: str) -> DocumentIndex:
        if doc_id not in self.indexes:
            raise KeyError(doc_id)
        return self.indexes[doc_id]

    def source_pdf(self, doc_id: str) -> Path:
        return self.settings.upload_dir / f"{doc_id}.pdf"

    def delete(self, doc_id: str) -> None:
        self.workspace.delete(doc_id)
        self.indexes.pop(doc_id, None)
        upload = self.settings.upload_dir / f"{doc_id}.pdf"
        if upload.exists():
            upload.unlink()

    def search(self, doc_id: str, query: str, *, use_rerank: bool = True):
        reranker = self.reranker if use_rerank else None
        index = self.get(doc_id)
        count = len(index.record.chunks)
        # A long file needs a wider candidate pool so a late page is not crowded out.
        k = 8 if count > 40 else 6
        candidates = min(80, max(24, count // 3))
        return index.search(query, self.embedder, reranker, k=k, candidates=candidates)

    def search_library(self, query: str, *, use_rerank: bool = True, k: int = 6):
        """Search every indexed document, then rank the pool on shared signals.

        Each document is retrieved on its own, because BM25 scores do not compare
        across indexes. The pooled chunks are then ordered by embedding cosine,
        which does share a space, and by how many query tokens they contain.
        """

        wide = HybridRetriever(k=8, candidates=24)
        query_vec = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        query_tokens = tokenize(query)
        chosen: dict[tuple[str, str], tuple] = {}
        for index in self.indexes.values():
            hits = wide.search(
                query,
                index.record.chunks,
                index.embeddings,
                self.embedder,
                index.bm25,
                None,
            )
            positions = {id(chunk): offset for offset, chunk in enumerate(index.record.chunks)}
            for hit in hits:
                hit.doc_id = index.record.doc_id
                hit.filename = index.record.filename
                row = positions.get(id(hit.chunk))
                dense = 0.0
                if row is not None and index.embeddings.size:
                    dense = float(index.embeddings[row] @ query_vec)
                overlap = 0
                if query_tokens:
                    have = set(tokenize(hit.chunk.embed_text))
                    overlap = sum(1 for token in query_tokens if token in have)
                key = (hit.doc_id, hit.chunk.chunk_id)
                previous = chosen.get(key)
                if previous is None or dense > previous[1]:
                    chosen[key] = (hit, dense, overlap)
        dense_order = sorted(chosen, key=lambda key: chosen[key][1], reverse=True)
        overlap_order = sorted(chosen, key=lambda key: (chosen[key][2], chosen[key][1]), reverse=True)
        fused_keys = fuse_keyed([dense_order, overlap_order], k=max(k, 24))
        pool = [chosen[key][0] for key in fused_keys]
        for hit, key in zip(pool, fused_keys):
            hit.score = chosen[key][1]
        reranker = self.reranker if use_rerank else None
        if reranker is not None and pool:
            scores = reranker.rerank(query, [hit.chunk for hit in pool])
            if scores is not None:
                paired = sorted(zip(pool, scores, strict=True), key=lambda item: item[1], reverse=True)
                pool = []
                for hit, score in paired:
                    hit.rerank_score = float(score)
                    pool.append(hit)
        top = pool[:k]
        for offset, hit in enumerate(top):
            hit.cite_id = f"s{offset:02d}"
        return top

    def ask(self, doc_id: str, question: str, history: list[dict] | None = None, *, use_rerank: bool = True):
        index = self.get(doc_id)
        retrieval_question = expand_followup(question, history)
        hits = self.search(doc_id, retrieval_question, use_rerank=use_rerank)
        result = self.generator().answer(
            question,
            hits,
            filename=index.record.filename,
            history=history,
        )
        if retrieval_question != question:
            result.warnings.append(
                "Retrieval expanded this follow-up with the previous question. The answer still uses the current wording."
            )
        reason = getattr(self.reranker, "disabled_reason", "") if use_rerank else ""
        if reason:
            result.warnings.append(f"Reranking was skipped ({reason}). Results are still fused BM25 and dense ranks.")
        return result

    def ask_library(self, question: str, history: list[dict] | None = None, *, use_rerank: bool = True):
        retrieval_question = expand_followup(question, history)
        hits = self.search_library(retrieval_question, use_rerank=use_rerank)
        names = sorted({hit.filename for hit in hits if hit.filename})
        result = self.generator().answer(
            question,
            hits,
            filename=", ".join(names) or "indexed documents",
            history=history,
            library=True,
        )
        if retrieval_question != question:
            result.warnings.append(
                "Retrieval expanded this follow-up with the previous question. The answer still uses the current wording."
            )
        reason = getattr(self.reranker, "disabled_reason", "") if use_rerank else ""
        if reason:
            result.warnings.append(f"Reranking was skipped ({reason}). Results are still fused BM25 and dense ranks.")
        return result

    def summarise(self, doc_id: str, focus: str = ""):
        index = self.get(doc_id)
        return self.generator().summarise(index.record.chunks, filename=index.record.filename, focus=focus)

    def extract(self, doc_id: str, instruction: str, *, use_rerank: bool = True):
        index = self.get(doc_id)
        hits = self.search(doc_id, instruction or index.record.filename, use_rerank=use_rerank)
        return self.generator().extract(
            index.record.chunks,
            instruction,
            filename=index.record.filename,
            hits=hits,
        )

    def run_workflow(self, doc_id: str, *, use_rerank: bool = True) -> dict:
        """Extract with the instruction for this document's class and save workflow.json."""

        index = self.get(doc_id)
        record = index.record
        instruction = instruction_for(record.classification)
        result = self.extract(doc_id, instruction, use_rerank=use_rerank)
        verdict = decide_fields(result.fields, result.summary)
        payload = {
            "doc_id": record.doc_id,
            "filename": record.filename,
            "classification": record.classification,
            "instruction": instruction,
            "summary": result.summary,
            "fields": result.fields,
            "accepted_fields": verdict["accepted_fields"],
            "rejected_fields": verdict["rejected_fields"],
            "decision": verdict["decision"],
            "tables": result.tables,
            "warnings": result.warnings + verdict["notes"],
            "model": result.model,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        self.workspace.write_payload(record.doc_id, "workflow.json", payload)
        return payload

    def generator(self) -> GroundedGenerator:
        if self._llm is None:
            self._llm = build_llm(self.settings)
        return GroundedGenerator(self._llm, context_chars=self.settings.context_chars)


def _embed_batched(embedder, texts: list[str], status) -> np.ndarray:
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    batch = 32
    parts = []
    for start in range(0, len(texts), batch):
        stop = min(start + batch, len(texts))
        if len(texts) > batch:
            status(f"Embedding chunks {start + 1}–{stop} of {len(texts)}")
        parts.append(np.asarray(embedder.embed_documents(texts[start:stop]), dtype=np.float32))
    return parts[0] if len(parts) == 1 else np.vstack(parts)


def section_outline(chunks: list[Chunk]) -> list[str]:
    seen: list[str] = []
    for chunk in chunks:
        label = chunk.section_label
        if label not in seen:
            seen.append(label)
    return seen


__all__ = ["Workbench", "DocumentParseError", "GenerationError", "section_outline"]
