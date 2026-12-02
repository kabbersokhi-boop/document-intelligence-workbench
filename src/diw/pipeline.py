"""Ingest: parse, classify, chunk, embed, persist.

Search and generation stay outside this class's parsing path so a missing
API key still lets you index a document and inspect chunks.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import shutil
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np

from diw.chunking import chunk_blocks
from diw.classify import CLASSIFIER_VERSION, classify_blocks
from diw.config import Settings, load_settings
from diw.evidence import (
    compare_requested, dimension_keys, focus_row, identifiers, query_terms, question_parts, relationship_evidence,
    requested_pages, requested_topics, supplement_technical_evidence, topic_neighbors, topic_overlap, topic_terms,
)
from diw.generation import GenerationError, GroundedGenerator, build_llm
from diw.parsing import DoclingParser, DocumentParseError, IngestionCancelled, ParseResult, available_memory_kib
from diw.preview import PDFIUM_LOCK
from diw.retrieval import CrossEncoderReranker, SentenceTransformerEmbedder, fuse_keyed
from diw.store import DocumentIndex, Workspace
from diw.textutil import tokenize
from diw.types import Chunk, DocumentRecord, Hit, ParsedBlock
from diw.followup import expand_followup
from diw.workflows import decide_fields, instruction_for


class CloudAccessError(GenerationError):
    """An analysis was blocked locally by the document selection or authorization."""


_MIN_AVAILABLE_KIB = 512 * 1024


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
        self._uses_workspace_models = embedder is None
        self.embedder = embedder if embedder is not None else SentenceTransformerEmbedder(self.settings.embed_model)
        if reranker is not None:
            self.reranker = reranker
        elif self.settings.rerank:
            self.reranker = CrossEncoderReranker(self.settings.rerank_model)
        else:
            self.reranker = None
        self._llm = llm
        self._history_key = self.workspace.history_signing_key() if self._composer else b""
        self.indexes: dict[str, DocumentIndex] = {}
        for index in self.workspace.load_all():
            self.indexes[index.record.doc_id] = index

    def ingest(self, path: Path, filename: str, on_status=None, ocr: bool | None = None, *, cancelled=None) -> DocumentRecord:
        def status(message):
            if cancelled is not None and cancelled():
                raise IngestionCancelled("Indexing cancelled. You can upload the PDF again.")
            available = available_memory_kib()
            if available is not None and available < _MIN_AVAILABLE_KIB:
                raise IngestionCancelled(
                    f"Indexing stopped with only {available // 1024} MiB of system memory available. "
                    "Close other apps and try again."
                )
            if on_status is not None:
                on_status(message)

        path = Path(path)
        limit = self.settings.max_upload_mb * 1024 * 1024
        if path.stat().st_size > limit:
            raise DocumentParseError(
                f"This file is larger than {self.settings.max_upload_mb} MB. Split it, or raise DIW_MAX_UPLOAD_MB."
            )
        hasher = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                hasher.update(block)
        with self.workspace.ingest_lock():
            with self.workspace.compute_lock():
                return self._ingest(path, Path(filename).name, hasher.hexdigest(), ocr, status)

    def _ingest(self, path: Path, filename: str, digest: str, ocr: bool | None, status) -> DocumentRecord:
        status("Checking the PDF and its existing index")
        existing = self.workspace.find_sha(digest)
        if existing is not None:
            if existing.page_count > self.settings.max_pages:
                raise DocumentParseError(
                    f"This PDF has {existing.page_count} pages. The workspace limit is "
                    f"{self.settings.max_pages} pages. Split the PDF before uploading it."
                )
            if not self._matches_local_pdf(existing):
                target = self.source_pdf(existing.doc_id)
                temporary = target.with_suffix(".pdf.tmp")
                try:
                    shutil.copyfile(path, temporary)
                    temporary.replace(target)
                finally:
                    temporary.unlink(missing_ok=True)
            if not existing.truncated:
                status("This file is already indexed.")
                if existing.doc_id not in self.indexes or self.indexes[existing.doc_id].record.truncated:
                    self.indexes[existing.doc_id] = self.workspace.load(existing.doc_id)
                return existing
            status("Rebuilding the earlier partial index")

        parser = self.parser
        if ocr is not None and ocr != getattr(self.parser, "ocr", ocr):
            parser = DoclingParser(ocr=ocr, max_pages=self.settings.max_pages)
        doc_id = existing.doc_id if existing else uuid4().hex[:12]
        target = self.source_pdf(doc_id)
        checkpoint = self.settings.index_dir / ".parse-checkpoint.json"
        use_checkpoint = type(parser) is DoclingParser
        parse_key = (digest, parser.ocr) if use_checkpoint else None
        if self._uses_workspace_models:
            try:
                self.workspace.claim_model_owner()
            except BlockingIOError as exc:
                raise DocumentParseError("Another Workbench process owns the models for this workspace.") from exc
        try:
            if existing is None:
                shutil.copyfile(path, target)
            parsed = _load_parsing_checkpoint(checkpoint, parse_key) if use_checkpoint else None
            if parsed is None or parsed.page_count > self.settings.max_pages:
                with PDFIUM_LOCK:
                    parsed = parser.parse(target, on_status=status)
                if use_checkpoint and parsed.page_count >= 120 and not parsed.pages_failed:
                    with suppress(OSError):
                        _save_parsing_checkpoint(checkpoint, parse_key, parsed)
            else:
                status("Resuming from the saved page extraction")
            record = self._index_parsed(
                parsed,
                doc_id=doc_id,
                filename=existing.filename if existing else filename,
                digest=digest,
                on_status=status,
            )
            if use_checkpoint and parsed.page_count >= 120:
                with suppress(OSError):
                    checkpoint.unlink(missing_ok=True)
            return record
        except Exception:
            if existing is None:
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
            classifier_version=CLASSIFIER_VERSION,
        )
        status("Saving the document index")
        self.workspace.save(record, embeddings)
        self.indexes[doc_id] = self.workspace.load(doc_id)
        return record

    def list_documents(self) -> list[DocumentRecord]:
        return [self.indexes[key].record for key in self.indexes]

    def get(self, doc_id: str) -> DocumentIndex:
        if doc_id not in self.indexes:
            raise KeyError(doc_id)
        return self.indexes[doc_id]

    def classification(self, doc_id: str) -> dict:
        index = self.get(doc_id)
        record = index.record
        override = self.workspace.classification_override(record)
        return {
            "classification": override or index.detected_type,
            "classification_override": override,
            "detected_classification": index.detected_type,
            "classification_reason": index.detection_reason,
            "indexed_classification": record.classification,
            "indexed_classification_reason": record.classification_reason,
        }

    def set_classification(self, doc_id: str, classification: str | None) -> dict:
        self.workspace.set_classification_override(self.get(doc_id).record, classification)
        return self.classification(doc_id)

    def source_pdf(self, doc_id: str) -> Path:
        return self.settings.upload_dir / f"{doc_id}.pdf"

    def delete(self, doc_id: str) -> None:
        with self.workspace.ingest_lock(), self.workspace.cloud_access_lock() if self._composer else nullcontext():
            self.workspace.delete(doc_id)
            self.indexes.pop(doc_id, None)
            self.source_pdf(doc_id).unlink(missing_ok=True)

    def search(self, doc_id: str, query: str, *, use_rerank: bool = True):
        index = self.get(doc_id)
        size = len(index.record.chunks)
        k = 10 if size > 250 else 8 if size > 40 else 6
        return self._search_indexes([index], query, use_rerank=use_rerank, k=k)

    def search_library(self, query: str, *, use_rerank: bool = True, k: int = 6, doc_ids: list[str] | None = None,
                       cover_topics: bool = False):
        indexes = list(self.indexes.values()) if doc_ids is None else [self.get(doc_id) for doc_id in doc_ids]
        if not indexes:
            return []
        top = self._search_indexes(indexes, query, use_rerank=use_rerank, k=k, cover_topics=cover_topics)
        for offset, hit in enumerate(top):
            hit.cite_id = f"s{offset:02d}"
        return top

    def _search_indexes(self, indexes, query: str, *, use_rerank: bool, k: int, cover_topics: bool = False):
        if self._uses_workspace_models:
            try:
                self.workspace.claim_model_owner()
            except BlockingIOError as exc:
                raise GenerationError("Another Workbench process owns the models for this workspace.") from exc
        try:
            with self.workspace.compute_lock(blocking=False):
                topics = requested_topics(query) if cover_topics else []
                if topics:
                    return self._search_topics(indexes, query, topics, use_rerank=use_rerank, k=k)
                return self._search_targets(indexes, query, use_rerank=use_rerank, k=k)
        except BlockingIOError as exc:
            raise GenerationError("The workspace is preparing document search. Try again when it finishes.") from exc

    def _search_targets(self, indexes, query: str, *, use_rerank: bool, k: int):
        parts = question_parts(query)
        if not parts and any(index.record.page_count > 120 for index in indexes):
            clauses = re.split(r"\s+and\s+", query, maxsplit=1, flags=re.I)
            if len(clauses) == 2 and all(len(query_terms(clause)) >= 2 for clause in clauses):
                parts = clauses
        # Keep one best result per subquestion ahead of general context. Each
        # subquestion uses a small local candidate pool and no cross-encoder.
        focused = [self._rank_indexes(indexes, part, k=2, use_rerank=False) for part in parts]
        overall = self._rank_indexes(indexes, query, k=k, use_rerank=use_rerank)
        ordered = [hits[0] for hits in focused if hits] + overall[:max(2, k // 2)]
        ordered.extend(hit for hits in focused for hit in hits[1:])
        ordered.extend(overall)
        unique = {}
        for hit in ordered:
            unique.setdefault((hit.doc_id, hit.chunk.chunk_id), hit)
        return list(unique.values())[:k]

    def _search_topics(self, indexes, query, topics, *, use_rerank: bool, k: int):
        """Give each requested facet a turn before filling the remaining context."""
        overall = self._rank_indexes(indexes, query, k=k, use_rerank=use_rerank)
        records = {index.record.doc_id: index.record for index in indexes}
        selected = {}
        covered_docs = set()
        doc_alternatives = {}
        context = []
        table_context = []
        option_context = []
        dimensions = dimension_keys(query)
        exact_dimensions = [
            Hit(chunk, 0.0, None, None, doc_id=record.doc_id, filename=record.filename)
            for record in records.values() for chunk in record.chunks
            if dimensions and dimension_keys(chunk.text) & dimensions
        ]
        dimension_chunks = {(hit.doc_id, hit.chunk.chunk_id) for hit in exact_dimensions}

        def add(hit):
            selected.setdefault((hit.doc_id, hit.chunk.chunk_id), hit)
            covered_docs.add(hit.doc_id)

        if overall:
            add(overall[0])
        collect_sequence = bool(re.search(r"\b(?:process|sequence|stages?|steps?)\b", query, re.I))
        for topic in topics:
            terms = topic_terms(topic)
            per_doc = {}
            ranked = self._rank_indexes(indexes, topic, k=max(8, k), use_rerank=False, per_doc=per_doc)
            candidates = list({(hit.doc_id, hit.chunk.chunk_id): hit
                               for hit in ranked + [hit for hits in per_doc.values() for hit in hits] + exact_dimensions}.values())
            scored = [(topic_overlap(terms, hit.chunk), hit) for hit in candidates]
            scored = [entry for entry in scored if entry[0]]
            scored.sort(key=lambda entry: (
                (entry[1].doc_id, entry[1].chunk.chunk_id) not in dimension_chunks,
                -entry[0], -len(terms & topic_terms(entry[1].chunk.section_label)),
            ))
            if not scored:
                continue
            _, best = scored[0]
            add(best)
            if (best.doc_id, best.chunk.chunk_id) in dimension_chunks and best.chunk.table_rows:
                table_context.extend(hit for hit in topic_neighbors(best, records[best.doc_id]) if hit.chunk.table_rows)
            for score, hit in scored:
                if score < min(2, len(terms)):
                    continue
                if hit.doc_id not in doc_alternatives or score > doc_alternatives[hit.doc_id][0]:
                    doc_alternatives[hit.doc_id] = (score, hit)
            if collect_sequence and re.search(r"\b(?:inspection|review|approval|testing|process)\b", topic, re.I):
                context.extend(topic_neighbors(best, records[best.doc_id]))
            elif re.search(r"\b(?:options|alternatives|variants)\b", topic, re.I):
                # A distinct document may represent different options. Prefer
                # a responsive heading before opening nearby rows or text.
                responsive = []
                for score, hit in scored:
                    if score < min(2, len(terms)):
                        continue
                    neighbors = topic_neighbors(hit, records[hit.doc_id])
                    tables = [neighbor for neighbor in neighbors if neighbor.chunk.table_rows]
                    heading = len(terms & topic_terms(hit.chunk.section_label))
                    responsive.append((heading, bool(tables), score, hit, tables or neighbors[:1]))
                per_source = {}
                for _, _, _, hit, neighbors in sorted(responsive, key=lambda entry: entry[:3], reverse=True):
                    per_source.setdefault(hit.doc_id, (hit, neighbors))
                for hit, neighbors in list(per_source.values())[:4]:
                    option_context.extend([hit, *neighbors])
            elif re.search(r"\b(?:process|workflow|manufacturing|assembly)\b", topic, re.I):
                context.extend(topic_neighbors(best, records[best.doc_id]))

        for doc_id, (_, hit) in doc_alternatives.items():
            if doc_id not in covered_docs:
                add(hit)
        for hit in table_context + option_context + context:
            add(hit)
        for hit in overall:
            add(hit)
        return list(selected.values())[:min(16, max(k, len(topics) + len(indexes) + 4))]

    def _rank_indexes(self, indexes, query: str, *, k: int, use_rerank: bool,
                      per_doc: dict[str, list[Hit]] | None = None):
        query_vec = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        terms = query_terms(query)
        codes = identifiers(query)
        chosen = {}
        direct = {}
        exact_signals = {}
        for index in indexes:
            record = index.record
            count = len(record.chunks)
            candidates = min(96, max(24, count // 3, record.page_count // 6))
            breadth = min(candidates, max(8, k, 8 + count // 80))
            hits = index.search(query, self.embedder, k=breadth, candidates=candidates, query_vec=query_vec)
            if per_doc is not None:
                per_doc[record.doc_id] = hits
            pages = requested_pages(query, record.page_count)
            for offset, chunk in enumerate(record.chunks):
                key = (record.doc_id, chunk.chunk_id)
                matching_pages = {page for page in pages if chunk.page_start <= page <= chunk.page_end}
                matching_codes = index.identifiers[offset] & codes
                heading_terms = query_terms(chunk.section_label) & terms if count > 40 else set()
                heading = len(heading_terms) >= 2
                if matching_pages or matching_codes or heading:
                    body = len(query_terms(chunk.text) & terms)
                    direct[key] = (bool(matching_pages), len(matching_codes), len(heading_terms), body, chunk.kind == "table")
                    exact_signals[key] = {("page", record.doc_id, page) for page in matching_pages} | {
                        ("code", record.doc_id, code) for code in matching_codes
                    }
                    hit = Hit(chunk, 0.0, None, None, doc_id=record.doc_id, filename=record.filename)
                    chosen[key] = (hit, float(index.embeddings[offset] @ query_vec), body)
            positions = {id(chunk): offset for offset, chunk in enumerate(record.chunks)}
            for hit in hits:
                key = (record.doc_id, hit.chunk.chunk_id)
                dense = float(index.embeddings[positions[id(hit.chunk)]] @ query_vec)
                overlap = len(set(tokenize(hit.chunk.embed_text)) & terms)
                chosen[key] = (hit, dense, overlap)
        dense_order = sorted(chosen, key=lambda key: -chosen[key][1])
        overlap_order = sorted(chosen, key=lambda key: -chosen[key][2])
        fused = fuse_keyed([dense_order, overlap_order], k=48)
        # Pin explicit page/identifier hits plus strong heading matches. Give
        # each requested identifier and page a shot before broader reranking.
        ranked_direct = sorted(direct, key=lambda key: (direct[key], chosen[key][1]), reverse=True)
        pinned = []
        covered = set()
        for key in ranked_direct:
            signals = exact_signals[key]
            if signals and not signals <= covered:
                pinned.append(key)
                covered.update(signals)
            if len(pinned) >= min(k, 5):
                break
        if not pinned and ranked_direct and direct[ranked_direct[0]][3] > 0:
            pinned.append(ranked_direct[0])
        pool = [chosen[key][0] for key in fused if key not in pinned]
        exact_single_lookup = len(indexes) == 1 and pinned and (
            any(signal[0] == "page" for signal in covered) or
            codes and codes <= {signal[2] for signal in covered if signal[0] == "code"}
        )
        available = available_memory_kib()
        reranker = self.reranker if use_rerank and not exact_single_lookup and (
            available is None or available >= 768 * 1024
        ) else None
        if reranker is not None and pool:
            scores = reranker.rerank(query, [hit.chunk for hit in pool])
            if scores is not None:
                for hit, score in zip(pool, scores, strict=True):
                    hit.rerank_score = float(score)
                pool.sort(key=lambda hit: hit.rerank_score, reverse=True)
        for hit, dense, _ in chosen.values():
            hit.score = dense
        return ([chosen[key][0] for key in pinned] + pool)[:k]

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
                k = 8 if any(record.page_count > 120 for record in records) or len(records) > 2 else 6
                hits = self.search_library(retrieval_question, use_rerank=use_rerank, k=k, doc_ids=doc_ids, cover_topics=True)
            elif requested_topics(retrieval_question):
                hits = self._search_indexes([self.get(doc_ids[0])], retrieval_question, use_rerank=use_rerank, k=8, cover_topics=True)
            else:
                hits = self.search(doc_ids[0], retrieval_question, use_rerank=use_rerank)
            if not compare_requested(question):
                for hit in hits:
                    if hit.chunk.table_rows:
                        hit.chunk = focus_row(hit.chunk, retrieval_question)
            technical = [record for record in records if self.classification(record.doc_id)["classification"]
                         in {"technical_catalogue", "technical", "material_test_certificate", "quality_inspection_report"}]
            extra = supplement_technical_evidence(technical, retrieval_question, hits)
            if extra:
                # Put supplemental passages ahead of lower-ranked matches
                # without displacing the first hit from each document.
                covered = {hit.doc_id for hit in hits[:2]}
                insertion = 2
                for position, hit in enumerate(hits[2:], start=2):
                    if hit.doc_id not in covered:
                        covered.add(hit.doc_id)
                        insertion = position + 1
                hits[insertion:insertion] = extra
            pairs = relationship_evidence(records, retrieval_question) if len(records) > 1 and compare_requested(question) else []
            if pairs and requested_topics(retrieval_question):
                # Shared footer details are weak evidence for a specific
                # technical facet. Retain linked identifiers or topic evidence.
                codes = identifiers(retrieval_question)
                facets = [topic_terms(topic) for topic in requested_topics(retrieval_question)]
                pairs = [pair for pair in pairs if identifiers(pair.label) & codes or any(
                    all(topic_overlap(terms, hit.chunk) >= min(2, len(terms)) for hit in (pair.left, pair.right))
                    for terms in facets
                )]
            if pairs or (library and extra):
                for offset, hit in enumerate(hit for pair in pairs for hit in (pair.left, pair.right)):
                    hit.cite_id = f"s{offset:02d}"
                for offset, hit in enumerate(hits, start=2 * len(pairs)):
                    hit.cite_id = f"s{offset:02d}"
            names = ", ".join(record.filename for record in records)
            result = self.generator().answer(question, hits, filename=names, history=history, library=library,
                                             evidence_pairs=pairs)
            if any(record.truncated for record in records):
                result.warnings.append("An earlier index covers only part of a selected PDF. Rebuild it in Documents for full coverage.")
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
        classification = self.classification(doc_id)["classification"]
        instruction = instruction_for(classification)
        result = self.extract(doc_id, instruction, use_rerank=use_rerank)
        verdict = decide_fields(result.fields, result.summary)
        payload = {
            "doc_id": record.doc_id,
            "filename": record.filename,
            "classification": classification,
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
        return (self._composer and self.settings.cursor_ai_always_on) or self.workspace.cloud_approved(record)

    def set_cloud_approval(self, doc_id: str, sha256: str, *, approved: bool) -> None:
        with self.workspace.cloud_access_lock():
            record = self.get(doc_id).record
            if self._composer and self.settings.cursor_ai_always_on:
                raise CloudAccessError("AI analysis is enabled for the entire workspace.")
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


def _load_parsing_checkpoint(path: Path, key) -> ParseResult | None:
    try:
        with path.open(encoding="utf-8") as handle:
            metadata = json.loads(handle.readline())
            if metadata != [1, *key]:
                return None
            fields = json.loads(handle.readline())
            for name in ("page_status", "page_methods"):
                fields[name] = {int(page): value for page, value in fields[name].items()}
            return ParseResult([ParsedBlock(**json.loads(line)) for line in handle], **fields)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _save_parsing_checkpoint(path: Path, key, parsed: ParseResult) -> None:
    temporary = path.with_suffix(".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps([1, *key]) + "\n")
            fields = {name: value for name, value in vars(parsed).items() if name != "blocks"}
            handle.write(json.dumps(fields) + "\n")
            for block in parsed.blocks:
                handle.write(json.dumps(asdict(block)) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _embed_batched(embedder, texts: list[str], status) -> np.ndarray:
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    batch = 16
    recovered = None
    for start in range(0, len(texts), batch):
        stop = min(start + batch, len(texts))
        status(f"Preparing search · sections {start + 1}–{stop} of {len(texts)}")
        vectors = np.asarray(embedder.embed_documents(texts[start:stop]), dtype=np.float32)
        if recovered is None:
            recovered = np.empty((len(texts), vectors.shape[1]), dtype=np.float32)
        recovered[start:stop] = vectors
    return recovered


def section_outline(chunks: list[Chunk]) -> list[str]:
    seen: list[str] = []
    for chunk in chunks:
        label = chunk.section_label
        if label not in seen:
            seen.append(label)
    return seen


__all__ = ["Workbench", "DocumentParseError", "GenerationError", "section_outline"]
