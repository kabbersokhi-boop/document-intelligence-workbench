"""On-disk indexes. Each document's manifest names its current embeddings."""

from __future__ import annotations

import json
import os
import re
from threading import Lock
from typing import TextIO
from uuid import uuid4
from contextlib import contextmanager, suppress
from pathlib import Path
from secrets import token_bytes
from tempfile import NamedTemporaryFile

import numpy as np

from diw.classify import CLASSIFIER_VERSION, DOCUMENT_TYPES, classify_chunks
from diw.evidence import identifiers
from diw.retrieval import HybridRetriever, build_bm25
from diw.types import DocumentRecord, Hit

_DOC_ID = re.compile(r"^[a-f0-9]{8,32}$")
_MODEL_OWNERS: dict[Path, TextIO] = {}
_MODEL_OWNER_LOCK = Lock()


class DocumentIndex:
    def __init__(self, record: DocumentRecord, embeddings: np.ndarray) -> None:
        self.record = record
        self.detected_type, self.detection_reason = record.classification, record.classification_reason
        if record.classifier_version < CLASSIFIER_VERSION and record.chunks:
            self.detected_type, self.detection_reason = classify_chunks(record.chunks)
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        if self.embeddings.ndim != 2 or self.embeddings.shape[0] != len(record.chunks):
            raise ValueError(
                f"Embedding rows ({self.embeddings.shape}) do not match {len(record.chunks)} chunks."
            )
        self.bm25 = build_bm25(record.chunks)
        self.retriever = HybridRetriever()
        self.identifiers = [identifiers(chunk.text) for chunk in record.chunks]

    def search(self, query: str, embedder, reranker=None, *, k: int | None = None,
               candidates: int | None = None, query_vec: np.ndarray | None = None) -> list[Hit]:
        retriever = self.retriever
        if k is not None or candidates is not None:
            retriever = HybridRetriever(
                k=k if k is not None else self.retriever.k,
                candidates=candidates if candidates is not None else self.retriever.candidates,
            )
        hits = retriever.search(
            query,
            self.record.chunks,
            self.embeddings,
            embedder,
            self.bm25,
            reranker,
            query_vec=query_vec,
        )
        for hit in hits:
            hit.doc_id = self.record.doc_id
            hit.filename = self.record.filename
        return hits


class Workspace:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, doc_id: str) -> Path:
        if not _DOC_ID.fullmatch(doc_id):
            raise ValueError("Invalid document id.")
        folder = self.root / doc_id
        if folder.resolve().parent != self.root.resolve():
            raise ValueError("Invalid document id.")
        return folder

    def save(self, record: DocumentRecord, embeddings: np.ndarray) -> None:
        folder = self.path_for(record.doc_id)
        folder.mkdir(parents=True, exist_ok=True)
        vector = folder / f"embeddings-{uuid4().hex}.npy"
        manifest = record.to_dict() | {"embeddings_file": vector.name}
        document_tmp = folder / f"{vector.stem}.json.tmp"
        with self._lock("index"):
            try:
                np.save(vector, np.asarray(embeddings, dtype=np.float32))
                document_tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                os.replace(document_tmp, folder / "document.json")
            except Exception:
                document_tmp.unlink(missing_ok=True)
                vector.unlink(missing_ok=True)
                raise
            for previous in folder.glob("embeddings*.npy"):
                if previous != vector:
                    with suppress(OSError):
                        previous.unlink(missing_ok=True)

    def write_payload(self, doc_id: str, name: str, payload: dict) -> Path:
        if name != "workflow.json":
            raise ValueError("Unsupported payload name.")
        folder = self.path_for(doc_id)
        folder.mkdir(parents=True, exist_ok=True)
        temporary = folder / f"{name}.tmp"
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        target = folder / name
        os.replace(temporary, target)
        return target

    def classification_override(self, record: DocumentRecord) -> str | None:
        path = self.path_for(record.doc_id) / "classification.json"
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        if stored["sha256"] == record.sha256 and stored["classification"] in DOCUMENT_TYPES:
            return stored["classification"]
        return None

    def set_classification_override(self, record: DocumentRecord, classification: str | None) -> None:
        if classification is not None and classification not in DOCUMENT_TYPES:
            raise ValueError("Unknown document type.")
        with self._lock("index"):
            folder = self.path_for(record.doc_id)
            if not (folder / "document.json").is_file():
                raise KeyError(record.doc_id)
            path = folder / "classification.json"
            if classification is None:
                path.unlink(missing_ok=True)
            else:
                temporary = path.with_suffix(".tmp")
                try:
                    temporary.write_text(json.dumps({"sha256": record.sha256, "classification": classification}),
                                         encoding="utf-8")
                    os.replace(temporary, path)
                finally:
                    temporary.unlink(missing_ok=True)

    def cloud_access_lock(self):
        return self._lock("cloud-access")

    def history_signing_key(self) -> bytes:
        """Keep conversation signatures valid across restarts of this workspace."""
        path = self.root / ".history-signing-key"
        with self._lock("history-signing"):
            try:
                key = path.read_bytes()
            except FileNotFoundError:
                key = token_bytes(32)
                with NamedTemporaryFile(dir=self.root, prefix=".history-signing-", delete=False) as output:
                    temporary = Path(output.name)
                    try:
                        output.write(key)
                        output.flush()
                        os.replace(temporary, path)
                    finally:
                        temporary.unlink(missing_ok=True)
            if len(key) != 32:
                raise ValueError("Invalid workspace history signing key.")
            return key

    def ingest_lock(self):
        return self._lock("ingest")

    def compute_lock(self, *, blocking: bool = True):
        return self._lock("compute", blocking=blocking)

    def claim_model_owner(self) -> None:
        """Keep one model-loading process per workspace until it exits."""
        import fcntl

        root = self.root.resolve()
        with _MODEL_OWNER_LOCK:
            if root in _MODEL_OWNERS:
                return
            handle = (root / ".model-owner.lock").open("a")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                handle.close()
                raise
            _MODEL_OWNERS[root] = handle

    @contextmanager
    def _lock(self, name: str, *, shared: bool = False, blocking: bool = True):
        import fcntl

        with (self.root / f".{name}.lock").open("a") as lock:
            operation = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
            fcntl.flock(lock, operation if blocking else operation | fcntl.LOCK_NB)
            yield

    def cloud_approved(self, record: DocumentRecord) -> bool:
        approval = self.path_for(record.doc_id) / "cloud-approval"
        try:
            return approval.read_text(encoding="ascii").strip() == record.sha256
        except (OSError, UnicodeError):
            return False

    def set_cloud_approval(self, record: DocumentRecord, approved: bool) -> None:
        approval = self.path_for(record.doc_id) / "cloud-approval"
        if approved:
            temporary = approval.with_suffix(".tmp")
            temporary.write_text(record.sha256, encoding="ascii")
            os.replace(temporary, approval)
        else:
            approval.unlink(missing_ok=True)

    def load(self, doc_id: str) -> DocumentIndex:
        with self._lock("index", shared=True):
            return self._load(doc_id)

    def _load(self, doc_id: str) -> DocumentIndex:
        folder = self.path_for(doc_id)
        data = json.loads((folder / "document.json").read_text(encoding="utf-8"))
        name = data.get("embeddings_file", "embeddings.npy")
        if not re.fullmatch(r"embeddings(?:-[a-f0-9]{32})?\.npy", name):
            raise ValueError("Invalid embeddings filename.")
        embeddings = np.load(folder / name, mmap_mode="r")
        return DocumentIndex(DocumentRecord.from_dict(data), embeddings)

    def load_all(self) -> list[DocumentIndex]:
        indexes = []
        if not self.root.exists():
            return indexes
        with self._lock("index", shared=True):
            for folder in sorted(self.root.iterdir()):
                if (folder / "document.json").is_file():
                    indexes.append(self._load(folder.name))
        indexes.sort(key=lambda item: item.record.created_at, reverse=True)
        return indexes

    def find_sha(self, digest: str) -> DocumentRecord | None:
        if not self.root.exists():
            return None
        for folder in self.root.iterdir():
            document = folder / "document.json"
            if not document.is_file():
                continue
            data = json.loads(document.read_text(encoding="utf-8"))
            if data.get("sha256") == digest:
                return DocumentRecord.from_dict(data)
        return None

    def delete(self, doc_id: str) -> None:
        folder = self.path_for(doc_id)
        with self._lock("index"):
            if not folder.exists():
                return
            for child in folder.iterdir():
                child.unlink()
            folder.rmdir()
