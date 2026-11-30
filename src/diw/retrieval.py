"""Hybrid retrieval: BGE dense vectors, BM25, reciprocal rank fusion, optional cross-encoder.

Dense search answers paraphrases. BM25 answers exact fees, party names, and
table cell strings. RRF merges the two lists without calibrating their raw
scores against each other. The cross-encoder only reorders the fused pool.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from diw.textutil import tokenize
from diw.types import Chunk, Hit

_BGE_QUERY = "Represent this sentence for searching relevant passages: "


class HashEmbedder:
    """Bag-of-tokens embedder for tests. Not used in the app."""

    dim = 128

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([_hash_vec(text, self.dim) for text in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return _hash_vec(text, self.dim)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            dim = self._dimension()
            return np.zeros((0, dim), dtype=np.float32)
        model = self._load()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        model = self._load()
        prompt = text if "bge" not in self.model_name.lower() else f"{_BGE_QUERY}{text}"
        vector = model.encode(
            prompt,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vector, dtype=np.float32)

    def _dimension(self) -> int:
        model = self._load()
        get_dim = getattr(model, "get_embedding_dimension", None)
        if callable(get_dim):
            return int(get_dim())
        return int(self.embed_query("dimension").shape[-1])

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model


class CrossEncoderReranker:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None
        self.disabled_reason = ""

    def rerank(self, query: str, chunks: list[Chunk]) -> list[float] | None:
        if not chunks:
            return []
        try:
            model = self._load()
            pairs = [(query, chunk.embed_text[:1800]) for chunk in chunks]
            scores = model.predict(pairs, batch_size=8, show_progress_bar=False)
            return [float(score) for score in scores]
        except Exception as exc:
            self.disabled_reason = f"{type(exc).__name__}: {exc}"
            return None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device="cpu")
        return self._model


@dataclass
class HybridRetriever:
    k: int = 6
    candidates: int = 24
    rrf_k: int = 60

    def search(
        self,
        query: str,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        embedder,
        bm25,
        reranker: CrossEncoderReranker | None = None,
        *,
        query_vec: np.ndarray | None = None,
    ) -> list[Hit]:
        if not chunks:
            return []
        if query_vec is None:
            query_vec = np.asarray(embedder.embed_query(query), dtype=np.float32)
        dense = _dense_order(query_vec, embeddings, self.candidates)
        lexical = _bm25_order(query, bm25, self.candidates)
        fused = reciprocal_rank_fusion([dense, lexical], self.rrf_k)
        if not fused:
            fused = list(range(min(self.k, len(chunks))))
        pool = fused[: self.candidates]
        rerank_scores: dict[int, float] = {}
        if reranker is not None and pool:
            ranked_count = min(48, len(pool))
            scores = reranker.rerank(query, [chunks[index] for index in pool[:ranked_count]])
            if scores is not None:
                paired = sorted(zip(pool[:ranked_count], scores, strict=True), key=lambda item: item[1], reverse=True)
                pool = [index for index, _score in paired] + pool[ranked_count:]
                rerank_scores = {index: float(score) for index, score in paired}
        dense_rank = _rank_map(dense)
        bm25_rank = _rank_map(lexical)
        hits: list[Hit] = []
        # Score displayed is the RRF score, computed once on the original fusion.
        rrf_scores = _rrf_scores([dense, lexical], self.rrf_k)
        for index in pool[: self.k]:
            hits.append(
                Hit(
                    chunk=chunks[index],
                    score=rrf_scores.get(index, 0.0),
                    dense_rank=dense_rank.get(index),
                    bm25_rank=bm25_rank.get(index),
                    rerank_score=rerank_scores.get(index),
                )
            )
        return hits


def fuse_keyed(rankings: list[list[tuple]], *, k: int = 6, rrf_k: int = 60) -> list[tuple]:
    """RRF over ranked keys. Used when scores from separate indexes share no scale."""

    scores: dict[tuple, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking):
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank + 1)
    ordered = sorted(scores, key=lambda key: scores[key], reverse=True)
    return ordered[:k]


def fuse_library(rankings: list[list[Hit]], *, k: int = 6, rrf_k: int = 60) -> list[Hit]:
    """Fuse per-document hit lists. BM25 scores are not comparable across indexes.

    Each inner list is already best-first. Fusion uses only those ranks.
    """

    scores: dict[tuple[str, str], float] = {}
    chosen: dict[tuple[str, str], Hit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking):
            key = (hit.doc_id, hit.chunk.chunk_id)
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank + 1)
            if key not in chosen:
                chosen[key] = hit
    ordered = sorted(scores, key=lambda key: scores[key], reverse=True)
    fused: list[Hit] = []
    for key in ordered[:k]:
        hit = chosen[key]
        hit.score = scores[key]
        fused.append(hit)
    return fused


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[int]:
    scores = _rrf_scores(rankings, k)
    return sorted(scores, key=lambda index: scores[index], reverse=True)


def _rrf_scores(rankings: list[list[int]], k: int) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, index in enumerate(ranking):
            scores[index] = scores.get(index, 0.0) + 1.0 / (k + rank + 1)
    return scores


def build_bm25(chunks: list[Chunk]):
    if not chunks:
        return None
    from rank_bm25 import BM25Okapi

    corpus = [tokenize(chunk.embed_text) or ["empty"] for chunk in chunks]
    return BM25Okapi(corpus)


def _dense_order(query_vec: np.ndarray, embeddings: np.ndarray, n: int) -> list[int]:
    if embeddings.size == 0:
        return []
    scores = embeddings @ query_vec
    count = min(n, scores.shape[0])
    # argpartition then sort the head so ties are stable enough for tests.
    if count == scores.shape[0]:
        order = np.argsort(-scores)
    else:
        head = np.argpartition(-scores, count - 1)[:count]
        order = head[np.argsort(-scores[head])]
    return [int(index) for index in order]


def _bm25_order(query: str, bm25, n: int) -> list[int]:
    tokens = tokenize(query)
    if bm25 is None or not tokens:
        return []
    scores = np.asarray(bm25.get_scores(tokens), dtype=np.float64)
    if scores.size == 0 or float(scores.max()) <= 0:
        return []
    count = min(n, scores.shape[0])
    head = np.argpartition(-scores, count - 1)[:count]
    order = head[np.argsort(-scores[head])]
    return [int(index) for index in order if scores[index] > 0]


def _rank_map(order: list[int]) -> dict[int, int]:
    return {index: rank + 1 for rank, index in enumerate(order)}


def _hash_vec(text: str, dim: int) -> np.ndarray:
    import hashlib

    vector = np.zeros(dim, dtype=np.float32)
    for token in tokenize(text):
        digest = hashlib.sha1(token.encode("utf-8")).digest()
        vector[int.from_bytes(digest[:4], "little") % dim] += 1.0
    norm = float(np.linalg.norm(vector))
    if norm:
        vector /= norm
    return vector
