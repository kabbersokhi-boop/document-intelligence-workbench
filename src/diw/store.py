"""On-disk indexes. One folder per document: document.json + embeddings.npy."""

from __future__ import annotations

import json
import os
import re
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from diw.retrieval import HybridRetriever, build_bm25
from diw.types import DocumentRecord, Hit

_DOC_ID = re.compile(r"^[a-f0-9]{8,32}$")


class DocumentIndex:
    def __init__(self, record: DocumentRecord, embeddings: np.ndarray) -> None:
        self.record = record
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        if self.embeddings.ndim != 2 or self.embeddings.shape[0] != len(record.chunks):
            raise ValueError(
                f"Embedding rows ({self.embeddings.shape}) do not match {len(record.chunks)} chunks."
            )
        self.bm25 = build_bm25(record.chunks)
        self.retriever = HybridRetriever()

    def search(self, query: str, embedder, reranker=None, *, k: int | None = None, candidates: int | None = None) -> list[Hit]:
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
        array = np.asarray(embeddings, dtype=np.float32)
        vector_tmp = folder / "embeddings.write.npy"
        np.save(vector_tmp, array)
        # np.save keeps a single .npy suffix when the path already ends in .npy.
        written = vector_tmp if vector_tmp.exists() else Path(str(vector_tmp) + ".npy")
        os.replace(written, folder / "embeddings.npy")
        payload = json.dumps(record.to_dict(), indent=2).encode("utf-8")
        document_tmp = folder / "document.json.tmp"
        document_tmp.write_bytes(payload)
        os.replace(document_tmp, folder / "document.json")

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

    @contextmanager
    def cloud_access_lock(self):
        import fcntl

        with (self.root / ".cloud-access.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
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
        folder = self.path_for(doc_id)
        data = json.loads((folder / "document.json").read_text(encoding="utf-8"))
        embeddings = np.load(folder / "embeddings.npy")
        return DocumentIndex(DocumentRecord.from_dict(data), embeddings)

    def load_all(self) -> list[DocumentIndex]:
        indexes = []
        if not self.root.exists():
            return indexes
        for folder in sorted(self.root.iterdir()):
            if (folder / "document.json").is_file() and (folder / "embeddings.npy").is_file():
                indexes.append(self.load(folder.name))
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
        if not folder.exists():
            return
        for child in folder.iterdir():
            child.unlink()
        folder.rmdir()
