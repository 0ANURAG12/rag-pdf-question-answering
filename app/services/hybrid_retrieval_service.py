"""
Hybrid Retrieval: Combines BM25 (keyword) + Vector (semantic) search with Reciprocal Rank Fusion.

This provides better recall for both exact keyword matches and semantic similarity.
"""

import asyncio
from typing import List, Dict, Any, Optional

from rank_bm25 import BM25Okapi

from app.config import settings
from app.exceptions import NoDocumentsIndexedError
from app.logging_config import get_logger
from app.services import embedding_service, query_expansion_service, rerank_service, vectorstore_service

logger = get_logger(__name__)


class HybridRetriever:
    """
    Hybrid retriever combining BM25 keyword search with vector semantic search.
    Uses Reciprocal Rank Fusion (RRF) to merge results.
    """

    def __init__(self):
        self._bm25: Optional[BM25Okapi] = None
        self._chunk_texts: List[str] = []
        self._chunk_metadatas: List[Dict[str, Any]] = []
        self._initialized = False

    def _rebuild_bm25_index(self) -> None:
        """Rebuild BM25 index from all chunks in vector store."""
        if not vectorstore_service.has_documents():
            self._bm25 = None
            self._chunk_texts = []
            self._chunk_metadatas = []
            return

        # Get all documents from ChromaDB
        collection = vectorstore_service._default_store._collection
        all_data = collection.get(include=["documents", "metadatas"])

        self._chunk_texts = all_data["documents"] or []
        self._chunk_metadatas = all_data["metadatas"] or []

        if self._chunk_texts:
            tokenized = [text.split() for text in self._chunk_texts]
            self._bm25 = BM25Okapi(tokenized)
            self._initialized = True
            logger.info("hybrid.bm25_rebuilt", extra={"chunks": len(self._chunk_texts)})
        else:
            self._bm25 = None
            self._initialized = False

    def _ensure_initialized(self) -> None:
        if not self._initialized or self._bm25 is None:
            self._rebuild_bm25_index()

    async def retrieve(
        self,
        question: str,
        top_k: int = None,
        document_id: Optional[str] = None,
        use_hybrid: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve using hybrid BM25 + Vector search with RRF.

        Args:
            question: User question
            top_k: Number of results to return
            document_id: Optional document filter
            use_hybrid: If False, fall back to vector-only search

        Returns:
            List of chunks with content, source, chunk_index, distance
        """
        if not vectorstore_service.has_documents():
            raise NoDocumentsIndexedError(
                "No documents have been uploaded yet. Please upload a PDF before asking questions."
            )

        k = settings.top_k if (top_k is None or top_k <= 0) else top_k
        k = min(k, settings.max_top_k)

        # Retrieve more candidates for reranker
        candidates = settings.rerank_candidates if settings.rerank_enabled else k
        fetch_k = max(candidates, k)

        if not use_hybrid or self._bm25 is None:
            # Fall back to vector-only
            return await self._vector_only_retrieve(question, fetch_k, document_id, k)

        # Hybrid retrieval: BM25 + Vector + RRF
        return await self._hybrid_retrieve(question, fetch_k, document_id, k)

    async def _vector_only_retrieve(
        self, question: str, fetch_k: int, document_id: Optional[str], k: int
    ) -> List[Dict[str, Any]]:
        """Original vector-only retrieval with query expansion and reranking."""
        queries = await query_expansion_service.expand_query(question)

        merged: Dict[str, Dict[str, Any]] = {}
        for query in queries:
            query_embedding = embedding_service.embed_query(query)
            results = vectorstore_service.query(query_embedding, top_k=fetch_k, document_id=document_id)
            for chunk in results:
                key = (chunk["source"], chunk["chunk_index"])
                existing = merged.get(key)
                if existing is None or chunk["distance"] < existing["distance"]:
                    merged[key] = chunk

        candidates = sorted(merged.values(), key=lambda chunk: chunk["distance"])
        return rerank_service.rerank(question, candidates, top_k=k)

    async def _hybrid_retrieve(
        self, question: str, fetch_k: int, document_id: Optional[str], k: int
    ) -> List[Dict[str, Any]]:
        """Hybrid BM25 + Vector retrieval with Reciprocal Rank Fusion."""
        self._ensure_initialized()

        if self._bm25 is None or not self._chunk_texts:
            return await self._vector_only_retrieve(question, fetch_k, document_id, k)

        # BM25 retrieval
        bm25_results = self._bm25_get_top_k(question, fetch_k, document_id)

        # Vector retrieval (with query expansion)
        vector_results = await self._vector_get_top_k(question, fetch_k, document_id)

        # Reciprocal Rank Fusion
        fused = self._reciprocal_rank_fusion(bm25_results, vector_results, k=fetch_k)

        # Rerank the fused results
        return rerank_service.rerank(question, fused, top_k=k)

    def _bm25_get_top_k(
        self, question: str, fetch_k: int, document_id: Optional[str]
    ) -> List[Dict[str, Any]]:
        """Get top-k results from BM25 index, filtered by document_id."""
        tokenized_query = question.split()
        scores = self._bm25.get_scores(tokenized_query)

        # Create (index, score) pairs
        scored_indices = [(i, scores[i]) for i in range(len(scores))]
        scored_indices.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in scored_indices:
            if len(results) >= fetch_k:
                break

            meta = self._chunk_metadatas[idx]
            if document_id and meta.get("document_id") != document_id:
                continue

            # Convert BM25 score to pseudo-distance (lower = better)
            # BM25 scores are positive, higher = more relevant
            # We invert: distance = 1 / (1 + score)
            distance = 1.0 / (1.0 + score)

            results.append({
                "content": self._chunk_texts[idx],
                "source": meta.get("source", ""),
                "chunk_index": meta.get("chunk_index", 0),
                "distance": distance,
                "_bm25_score": score,
                "_source": "bm25",
            })

        return results

    async def _vector_get_top_k(
        self, question: str, fetch_k: int, document_id: Optional[str]
    ) -> List[Dict[str, Any]]:
        """Get top-k results from vector store with query expansion."""
        queries = await query_expansion_service.expand_query(question)

        merged: Dict[str, Dict[str, Any]] = {}
        for query in queries:
            query_embedding = embedding_service.embed_query(query)
            results = vectorstore_service.query(query_embedding, top_k=fetch_k, document_id=document_id)
            for chunk in results:
                key = (chunk["source"], chunk["chunk_index"])
                existing = merged.get(key)
                if existing is None or chunk["distance"] < existing["distance"]:
                    merged[key] = chunk

        candidates = sorted(merged.values(), key=lambda chunk: chunk["distance"])
        for c in candidates:
            c["_source"] = "vector"
        return candidates

    def _reciprocal_rank_fusion(
        self,
        bm25_results: List[Dict[str, Any]],
        vector_results: List[Dict[str, Any]],
        k: int,
        k_const: int = 60,
    ) -> List[Dict[str, Any]]:
        """
        Reciprocal Rank Fusion (RRF) to merge two ranked lists.

        RRF score = sum(1 / (k + rank_i)) for each list where the doc appears.
        """
        # Build rank maps
        bm25_ranks = { (r["source"], r["chunk_index"]): i for i, r in enumerate(bm25_results) }
        vector_ranks = { (r["source"], r["chunk_index"]): i for i, r in enumerate(vector_results) }

        all_keys = set(bm25_ranks.keys()) | set(vector_ranks.keys())

        fused_scores = {}
        for key in all_keys:
            score = 0.0
            if key in bm25_ranks:
                score += 1.0 / (k_const + bm25_ranks[key] + 1)
            if key in vector_ranks:
                score += 1.0 / (k_const + vector_ranks[key] + 1)
            fused_scores[key] = score

        # Sort by RRF score (higher = better)
        sorted_keys = sorted(fused_scores.keys(), key=lambda x: fused_scores[x], reverse=True)

        # Build merged results preserving original chunk data
        # Prefer vector result data (has distance), fall back to BM25
        bm25_map = { (r["source"], r["chunk_index"]): r for r in bm25_results }
        vector_map = { (r["source"], r["chunk_index"]): r for r in vector_results }

        merged = []
        for key in sorted_keys[:k]:
            chunk = vector_map.get(key) or bm25_map.get(key)
            if chunk:
                # Add RRF score as metadata
                chunk["_rrf_score"] = fused_scores[key]
                merged.append(chunk)

        return merged


# Singleton instance
_hybrid_retriever = HybridRetriever()


async def hybrid_retrieve(
    question: str,
    top_k: int = None,
    document_id: Optional[str] = None,
    use_hybrid: bool = True,
) -> List[Dict[str, Any]]:
    """Module-level function for hybrid retrieval."""
    return await _hybrid_retriever.retrieve(question, top_k, document_id, use_hybrid)


# Alias for compatibility with retrieval_service interface
retrieve = hybrid_retrieve


def rebuild_bm25_index() -> None:
    """Force rebuild of BM25 index (call after new document ingestion)."""
    _hybrid_retriever._rebuild_bm25_index()