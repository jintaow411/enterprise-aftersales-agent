"""Hybrid RAG Retriever: Parent-Child + Metadata Filter + BM25 + FAISS + RRF + Cross-Encoder."""

from collections import Counter
import math
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.config import settings
from app.rag.loader import ChildChunk, ParentChunk, load_parent_child_chunks
from app.schemas.models import RetrievedChunk

try:
    import faiss  # type: ignore
except ImportError:
    faiss = None

try:
    from rank_bm25 import BM25Okapi  # type: ignore
except ImportError:
    BM25Okapi = None


def tokenize_zh_en(text: str) -> List[str]:
    """Zero-dependency Chinese bigram + alphanumeric word tokenizer for BM25 & lexical rerank."""
    text = text.lower()
    tokens: List[str] = []
    # Keep alphanumeric identifiers like SKU-CUSTOM-09, ORD-20260918-882, 504, VIP
    tokens.extend(re.findall(r"[a-z0-9][a-z0-9_-]*", text))
    # Chinese character unigrams + bigrams for strong recall without jieba dependency
    zh_runs = re.findall(r"[\u4e00-\u9fff]+", text)
    for run in zh_runs:
        for ch in run:
            tokens.append(ch)
        for i in range(len(run) - 1):
            tokens.append(run[i : i + 2])
    return tokens


class _LightweightHashEmbedder:
    """Deterministic local n-gram vector encoder for zero-download offline tests."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def encode(self, texts: List[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            for tok in tokenize_zh_en(text):
                idx = hash(tok) % self.dim
                mat[row_idx, idx] += 1.0
            norm = np.linalg.norm(mat[row_idx])
            if norm > 0:
                mat[row_idx] /= norm
        return mat


class _BGEEmbedder:
    """Sentence-Transformers BGE embedder with automatic lightweight fallback."""

    def __init__(self, model_name: str, lightweight: bool = False) -> None:
        self.lightweight = lightweight
        self._model = None
        if not lightweight:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                self._model = SentenceTransformer(model_name)
            except Exception:
                self.lightweight = True
        if self.lightweight:
            self._fallback = _LightweightHashEmbedder()

    def encode(self, texts: List[str]) -> np.ndarray:
        if self._model is not None:
            vecs = self._model.encode(texts, normalize_embeddings=True)
            return np.asarray(vecs, dtype=np.float32)
        return self._fallback.encode(texts)


class _CrossEncoderReranker:
    """BGE Cross-Encoder reranker with calibrated lexical-overlap fallback for offline tests."""

    def __init__(self, model_name: str, lightweight: bool = False) -> None:
        self.lightweight = lightweight
        self._model = None
        if not lightweight:
            try:
                from sentence_transformers import CrossEncoder  # type: ignore

                self._model = CrossEncoder(model_name)
            except Exception:
                self.lightweight = True

    def score(self, query: str, docs: List[str]) -> List[float]:
        if not docs:
            return []
        if self._model is not None:
            raw_scores = self._model.predict([(query, d) for d in docs])
            # Sigmoid normalize logits to [0, 1]
            return [float(1.0 / (1.0 + math.exp(-float(s)))) for s in raw_scores]

        # Calibrated lexical overlap + bigram precision fallback in [0, 1]
        q_tokens = set(tokenize_zh_en(query))
        q_bigrams = {t for t in q_tokens if len(t) >= 2}
        scores: List[float] = []
        for doc in docs:
            d_tokens = set(tokenize_zh_en(doc))
            if not q_tokens:
                scores.append(0.0)
                continue
            unigram_cov = len(q_tokens & d_tokens) / max(1, len(q_tokens))
            bigram_cov = (
                len(q_bigrams & d_tokens) / max(1, len(q_bigrams)) if q_bigrams else unigram_cov
            )
            score = min(1.0, 0.35 * unigram_cov + 0.65 * bigram_cov * 1.45)
            scores.append(round(float(score), 4))
        return scores


class HybridRAGRetriever:
    """Supports both V1 (naive dense, no metadata filter) and V2/V3 (Parent-Child Hybrid + RRF + Rerank)."""

    def __init__(
        self,
        kb_dir: Optional[Path] = None,
        lightweight: Optional[bool] = None,
        rerank_min_score: Optional[float] = None,
    ) -> None:
        self.kb_dir = kb_dir or settings.resolved_kb_dir()
        self.lightweight = (
            settings.use_lightweight_retriever if lightweight is None else lightweight
        )
        self.rerank_min_score = (
            settings.rerank_min_score if rerank_min_score is None else rerank_min_score
        )
        self.parents, self.children = load_parent_child_chunks(self.kb_dir)
        self.embedder = _BGEEmbedder(settings.embedding_model, lightweight=self.lightweight)
        self.reranker = _CrossEncoderReranker(settings.reranker_model, lightweight=self.lightweight)

        self._child_texts = [c.text for c in self.children]
        self._embeddings = self.embedder.encode(self._child_texts)
        self._faiss_index = None
        if faiss is not None and len(self._embeddings) > 0:
            dim = self._embeddings.shape[1]
            self._faiss_index = faiss.IndexFlatIP(dim)
            self._faiss_index.add(self._embeddings)

        self._tokenized_corpus = [tokenize_zh_en(t) for t in self._child_texts]
        self._bm25 = BM25Okapi(self._tokenized_corpus) if BM25Okapi is not None else None

    def _dense_search(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        q_vec = self.embedder.encode([query])
        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q_vec, min(top_k, len(self.children)))
            return [
                (int(idx), float(sc))
                for idx, sc in zip(indices[0], scores[0])
                if idx >= 0
            ]
        # Pure numpy inner product fallback
        sims = (self._embeddings @ q_vec[0]).tolist()
        ranked = sorted(enumerate(sims), key=lambda x: x[1], reverse=True)
        return [(idx, float(sc)) for idx, sc in ranked[:top_k]]

    def _bm25_search(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        q_toks = tokenize_zh_en(query)
        if self._bm25 is not None:
            scores = self._bm25.get_scores(q_toks)
            ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
            return [(idx, float(sc)) for idx, sc in ranked[:top_k]]
        # Pure Python TF-IDF/BM25-lite fallback
        scores_list: List[Tuple[int, float]] = []
        q_set = Counter(q_toks)
        for idx, doc_toks in enumerate(self._tokenized_corpus):
            d_cnt = Counter(doc_toks)
            score = sum(min(q_set[t], d_cnt[t]) for t in q_set) / math.sqrt(len(doc_toks) + 1)
            scores_list.append((idx, float(score)))
        scores_list.sort(key=lambda x: x[1], reverse=True)
        return scores_list[:top_k]

    @staticmethod
    def rrf_fuse(
        dense_hits: List[Tuple[int, float]],
        bm25_hits: List[Tuple[int, float]],
        k: int = 60,
    ) -> List[Tuple[int, float]]:
        fused: Dict[int, float] = {}
        for rank, (idx, _) in enumerate(dense_hits, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
        for rank, (idx, _) in enumerate(bm25_hits, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
        return sorted(fused.items(), key=lambda x: x[1], reverse=True)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        mode: str = "v3",
    ) -> Tuple[List[RetrievedChunk], bool]:
        """
        Retrieve chunks and return (chunks, is_sufficient).
        - mode='v1': naive dense retrieval, NO metadata filter (deprecated docs leak), NO rerank gate.
        - mode='v2'/'v3': active-only metadata filter + BM25/Dense RRF + Cross-Encoder + Parent expansion.
        """
        if not self.children:
            return [], False

        if mode == "v1":
            dense_hits = self._dense_search(query, top_k=top_k)
            results: List[RetrievedChunk] = []
            for idx, sc in dense_hits:
                child = self.children[idx]
                results.append(
                    RetrievedChunk(
                        chunk_id=child.chunk_id,
                        parent_id=child.parent_id,
                        doc_id=child.doc_id,
                        title=child.title,
                        status=child.status,
                        effective_date=child.effective_date,
                        child_text=child.text,
                        parent_text=child.text,  # V1 naive: no parent expansion
                        score=round(sc, 4),
                    )
                )
            return results, True  # V1 has no abstention gate

        # V2/V3: Hybrid dual-channel + active metadata hard filter + RRF + Cross-Encoder
        candidate_k = min(len(self.children), max(10, top_k * 4))
        dense_hits = [
            (idx, sc)
            for idx, sc in self._dense_search(query, top_k=candidate_k)
            if self.children[idx].status == "active"
        ]
        bm25_hits = [
            (idx, sc)
            for idx, sc in self._bm25_search(query, top_k=candidate_k)
            if self.children[idx].status == "active"
        ]
        fused = self.rrf_fuse(dense_hits, bm25_hits)[: max(6, top_k * 2)]
        if not fused:
            return [], False

        cand_children = [self.children[idx] for idx, _ in fused]
        cand_parents = [self.parents[c.parent_id] for c in cand_children]
        rerank_scores = self.reranker.score(query, [p.text for p in cand_parents])

        paired = sorted(
            zip(cand_children, cand_parents, rerank_scores),
            key=lambda x: x[2],
            reverse=True,
        )

        # Deduplicate by parent_id so we never feed duplicate parent sections to LLM
        seen_parents = set()
        results = []
        for child, parent, score in paired:
            if parent.parent_id in seen_parents:
                continue
            seen_parents.add(parent.parent_id)
            results.append(
                RetrievedChunk(
                    chunk_id=child.chunk_id,
                    parent_id=parent.parent_id,
                    doc_id=parent.doc_id,
                    title=parent.title,
                    status=parent.status,
                    effective_date=parent.effective_date,
                    child_text=child.text,
                    parent_text=parent.text,
                    score=round(float(score), 4),
                )
            )
            if len(results) >= top_k:
                break

        top_score = results[0].score if results else 0.0
        is_sufficient = top_score >= self.rerank_min_score
        return results, is_sufficient
