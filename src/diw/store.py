"""On-disk indexes. One folder per document: document.json + embeddings.npy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from diw.retrieval import HybridRetriever, build_bm25
from diw.types import DocumentRecord, Hit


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

    def search(self, query: str, embedder, reranker=None) -> list[Hit]:
        return self.retriever.search(
            query,
            self.record.chunks,
            self.embeddings,
            embedder,
            self.bm25,
            reranker,
        )


class Workspace:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, doc_id: str) -> Path:
        return self.root / doc_id

    def save(self, record: DocumentRecord, embeddings: np.ndarray) -> None:
        folder = self.path_for(record.doc_id)
        folder.mkdir(parents=True, exist_ok=True)
        payload = record.to_dict()
        (folder / "document.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        np.save(folder / "embeddings.npy", np.asarray(embeddings, dtype=np.float32))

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
