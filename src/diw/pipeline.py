"""Ingest: parse, classify, chunk, embed, persist.

Search and generation stay outside this class's parsing path so a missing
API key still lets you index a document and inspect chunks.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from contextlib import contextmanager, nullcontext
from secrets import token_bytes
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np

from diw.chunking import chunk_blocks
from diw.classify import classify_blocks
from diw.config import Settings, load_settings
from diw.generation import GenerationError, GroundedGenerator, build_llm
from diw.parsing import DoclingParser, DocumentParseError, ParseResult
from diw.preview import PDFIUM_LOCK
from diw.retrieval import CrossEncoderReranker, HybridRetriever, SentenceTransformerEmbedder, fuse_keyed
from diw.store import DocumentIndex, Workspace
from diw.textutil import tokenize
from diw.types import Chunk, DocumentRecord, ParsedBlock
from diw.followup import expand_followup
from diw.workflows import decide_fields, instruction_for


class CloudAccessError(GenerationError):
    """An analysis was blocked locally by the document selection or authorization."""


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
        self._history_key = token_bytes(32)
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
            if not self._matches_local_pdf(existing):
                self.source_pdf(existing.doc_id).write_bytes(data)
            return existing

        parser = self.parser
        if ocr is not None and ocr != getattr(self.parser, "ocr", ocr):
            parser = DoclingParser(ocr=ocr, max_pages=self.settings.max_pages)
        doc_id = uuid4().hex[:12]
        target = self.source_pdf(doc_id)
        try:
            target.write_bytes(data)
            with PDFIUM_LOCK:
                parsed = parser.parse(target, on_status=status)
            return self._index_parsed(
                parsed,
                doc_id=doc_id,
                filename=Path(filename).name,
                digest=digest,
                on_status=status,
            )
        except Exception:
            target.unlink(missing_ok=True)
            raise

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
        status("Organizing document content")
        label, reason = classify_blocks(parsed.blocks)
        chunks = chunk_blocks(parsed.blocks, page_boundaries=True)
        status("Preparing document search")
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
            pages_processed=parsed.pages_processed if parsed.pages_processed else None,
            pages_ocr=list(parsed.pages_ocr) if parsed.pages_processed else None,
            page_status=parsed.page_status,
            page_methods=parsed.page_methods,
        )
        self.workspace.save(record, embeddings)
        self.indexes[doc_id] = self.workspace.load(doc_id)
        status("Document ready")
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
        with self.workspace.cloud_access_lock() if self._composer else nullcontext():
            self.workspace.delete(doc_id)
            self.indexes.pop(doc_id, None)
            self.source_pdf(doc_id).unlink(missing_ok=True)

    def search(self, doc_id: str, query: str, *, use_rerank: bool = True):
        reranker = self.reranker if use_rerank else None
        index = self.get(doc_id)
        count = len(index.record.chunks)
        # A long file needs a wider candidate pool so a late page is not crowded out.
        k = 8 if count > 40 else 6
        candidates = min(80, max(24, count // 3))
        return index.search(query, self.embedder, reranker, k=k, candidates=candidates)

    def search_library(self, query: str, *, use_rerank: bool = True, k: int = 6, doc_ids: list[str] | None = None):
        """Search the selected indexes, then rank the pool on shared signals.

        Each document is retrieved on its own, because BM25 scores do not compare
        across indexes. The pooled chunks are then ordered by embedding cosine,
        which does share a space, and by how many query tokens they contain.
        """

        wide = HybridRetriever(k=8, candidates=24)
        query_vec = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        query_tokens = tokenize(query)
        chosen: dict[tuple[str, str], tuple] = {}
        indexes = self.indexes.values() if doc_ids is None else [self.get(doc_id) for doc_id in doc_ids]
        for index in indexes:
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

    def ask(self, doc_id: str, question: str, history: list[dict] | None = None, *,
            use_rerank: bool = True, history_token: str = ""):
        return self._answer([doc_id], question, history, use_rerank, history_token, library=False)

    def ask_library(self, question: str, history: list[dict] | None = None, *,
                    use_rerank: bool = True, doc_ids: list[str] | None = None, history_token: str = ""):
        if doc_ids is None and self._composer:
            raise CloudAccessError("Select the documents you want to include.")
        return self._answer(doc_ids if doc_ids is not None else list(self.indexes), question,
                            history, use_rerank, history_token, library=True)

    def _answer(self, doc_ids, question, history, use_rerank, history_token, *, library):
        doc_ids = sorted(set(doc_ids))
        if not doc_ids:
            raise CloudAccessError("Select at least one document.")
        with self._cloud_access(doc_ids) as records:
            prior_questions = []
            if self._composer and history:
                if len(history) > 3 or any(turn.get("role") != "user" or not isinstance(turn.get("content"), str) for turn in history):
                    raise CloudAccessError("Start a new conversation to use this document selection.")
                prior_questions = [turn["content"] for turn in history]
                if not hmac.compare_digest(history_token, self._sign_history(records, prior_questions)):
                    raise CloudAccessError("Start a new conversation to use this document selection.")
            retrieval_question = expand_followup(question, history)
            if retrieval_question != question and len(prior_questions) > 1:
                retrieval_question = " ".join([question, *reversed([item[:400] for item in prior_questions])])
            if library:
                hits = self.search_library(retrieval_question, use_rerank=use_rerank, doc_ids=doc_ids)
            else:
                hits = self.search(doc_ids[0], retrieval_question, use_rerank=use_rerank)
            names = ", ".join(record.filename for record in records)
            result = self.generator().answer(question, hits, filename=names, history=history, library=library)
            if retrieval_question != question:
                result.warnings.append(
                    "Retrieval expanded this follow-up with the previous question. The answer still uses the current wording."
                )
            reason = getattr(self.reranker, "disabled_reason", "") if use_rerank else ""
            if reason:
                result.warnings.append(f"Reranking was skipped ({reason}). Results are still fused BM25 and dense ranks.")
            self._attach_receipt(result, names, question, "" if library else doc_ids[0])
            if self._composer:
                result.history_token = self._sign_history(records, (prior_questions + [question])[-3:])
            return result

    def _sign_history(self, records: list[DocumentRecord], questions: list[str]) -> str:
        scope = [(record.doc_id, record.sha256) for record in records]
        return hmac.digest(self._history_key, json.dumps([scope, questions]).encode(), "sha256").hex()

    def summarise(self, doc_id: str, focus: str = ""):
        with self._cloud_access([doc_id]) as (record,):
            result = self.generator().summarise(record.chunks, filename=record.filename, focus=focus)
            self._attach_receipt(result, record.filename, focus or "Document summary", doc_id)
            return result

    def extract(self, doc_id: str, instruction: str, *, use_rerank: bool = True):
        with self._cloud_access([doc_id]) as (record,):
            hits = self.search(doc_id, instruction or record.filename, use_rerank=use_rerank)
            result = self.generator().extract(record.chunks, instruction, filename=record.filename, hits=hits)
            self._attach_receipt(result, record.filename, instruction, doc_id)
            return result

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
            "inference": result.inference,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        self.workspace.write_payload(record.doc_id, "workflow.json", payload)
        return payload

    @property
    def _composer(self) -> bool:
        return self.settings.llm_provider == "cursor_composer"

    def cloud_eligible(self, record: DocumentRecord) -> bool:
        return self.workspace.cloud_approved(record)

    def set_cloud_approval(self, doc_id: str, sha256: str, *, approved: bool) -> None:
        with self.workspace.cloud_access_lock():
            record = self.get(doc_id).record
            if record.sha256 != sha256:
                raise CloudAccessError("The document changed. Review it again before changing its approval.")
            if approved and not self._matches_local_pdf(record):
                raise CloudAccessError("The local PDF could not be verified. Upload it again before enabling AI analysis.")
            self.workspace.set_cloud_approval(record, approved)

    def _matches_local_pdf(self, record: DocumentRecord) -> bool:
        digest = hashlib.sha256()
        try:
            with self.source_pdf(record.doc_id).open("rb") as pdf:
                for block in iter(lambda: pdf.read(1024 * 1024), b""):
                    digest.update(block)
        except OSError:
            return False
        return digest.hexdigest() == record.sha256

    @contextmanager
    def _cloud_access(self, doc_ids: list[str]):
        # Keep approvals valid through submission, including across local API and UI processes.
        with self.workspace.cloud_access_lock() if self._composer else nullcontext():
            records = [self.get(doc_id).record for doc_id in doc_ids]
            if self._composer:
                if any(not self.cloud_eligible(record) for record in records):
                    raise CloudAccessError("Enable AI analysis for every selected document before continuing.")
                if any(not self._matches_local_pdf(record) for record in records):
                    raise CloudAccessError("A selected PDF could not be verified. Upload it again before continuing.")
            yield records

    def _attach_receipt(self, result, document: str, question: str, doc_id: str = "") -> None:
        if not hasattr(self._llm, "record_sources"):
            return
        citations = [asdict(citation) for citation in result.citations]
        for citation in citations:
            if not citation["doc_id"]:
                citation.update(doc_id=doc_id, filename=document)
        warnings = list(result.warnings)
        if hasattr(result, "uncited"):
            warnings.extend(f"Uncited: {sentence}" for sentence in result.uncited)
            warnings.extend(f"Unknown source: {source}" for source in result.unknown_citations)
        result.inference = self._llm.record_sources(
            citations, answer=getattr(result, "text", None) or getattr(result, "summary", ""),
            document=document, question=question, warnings=warnings, fields=getattr(result, "fields", None),
        )

    def generator(self) -> GroundedGenerator:
        if self._llm is None:
            self._llm = build_llm(self.settings)
        if hasattr(self._llm, "clear_receipt"):
            self._llm.clear_receipt()
        return GroundedGenerator(self._llm, context_chars=self.settings.context_chars)


def _embed_batched(embedder, texts: list[str], status) -> np.ndarray:
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    batch = 32
    parts = []
    for start in range(0, len(texts), batch):
        stop = min(start + batch, len(texts))
        if len(texts) > batch:
            status(f"Preparing search · {stop} of {len(texts)} sections")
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
