"""On-disk indexes. One folder per document: document.json + embeddings.npy."""

from __future__ import annotations

import json
import os
import re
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
