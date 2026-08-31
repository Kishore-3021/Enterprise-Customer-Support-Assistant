"""
Hybrid retriever: Vector search + BM25 with fusion.
"""

from typing import List, Dict, Any, Optional
from collections import defaultdict
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from rank_bm25 import BM25Okapi
import re

from src.config import TOP_K, HYBRID_ALPHA, SOURCE_TYPES


class HybridRetriever:
    """Combines dense (vector) and sparse (BM25) retrieval with RRF fusion."""

    def __init__(self, vectorstore: Chroma, documents: List[Document] = None):
        self.vectorstore = vectorstore
        self.documents = documents or []
        self.bm25 = None
        self.doc_map = {}

        if documents:
            self._build_bm25(documents)

    def _build_bm25(self, documents: List[Document]):
        """Build BM25 index from documents."""
        tokenized = []
        for i, doc in enumerate(documents):
            tokens = self._tokenize(doc.page_content)
            tokenized.append(tokens)
            self.doc_map[i] = doc
        self.bm25 = BM25Okapi(tokenized)
        print(f"BM25 index built with {len(documents)} documents")

    def _tokenize(self, text: str) -> List[str]:
        text = text.lower()
        return re.findall(r"\b\w+\b", text)

    def vector_search(self, query: str, k: int = TOP_K) -> List[Document]:
        """Dense vector similarity search."""
        return self.vectorstore.similarity_search(query, k=k)

    def bm25_search(self, query: str, k: int = TOP_K) -> List[Document]:
        """Sparse BM25 keyword search."""
        if self.bm25 is None:
            return []
        tokens = self._tokenize(query)
        scores = self.bm25.get_scores(tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.doc_map[i] for i in top_indices if scores[i] > 0]

    def reciprocal_rank_fusion(
        self,
        result_lists: List[List[Document]],
        k: int = 60,
    ) -> List[Document]:
        """Reciprocal Rank Fusion (RRF) to merge multiple ranked lists."""
        rrf_scores: Dict[str, float] = defaultdict(float)
        doc_lookup: Dict[str, Document] = {}

        for results in result_lists:
            for rank, doc in enumerate(results):
                # Use content hash as key for deduplication
                key = doc.page_content[:200]  # simple content-based key
                rrf_scores[key] += 1.0 / (k + rank + 1)
                doc_lookup[key] = doc

        # Sort by RRF score
        sorted_keys = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        return [doc_lookup[key] for key in sorted_keys]

    def retrieve(self, query: str, k: int = TOP_K) -> List[Document]:
        """Hybrid retrieval with RRF fusion."""
        vector_results = self.vector_search(query, k=k * 2)
        bm25_results = self.bm25_search(query, k=k * 2)

        if not bm25_results:
            return vector_results[:k]

        fused = self.reciprocal_rank_fusion([vector_results, bm25_results])
        return fused[:k]

    def retrieve_with_scores(self, query: str, k: int = TOP_K) -> List[Dict[str, Any]]:
        """Retrieve and return documents with source metadata."""
        docs = self.retrieve(query, k=k)
        results = []
        for i, doc in enumerate(docs):
            source_type = doc.metadata.get("source_type", "unknown")
            results.append({
                "rank": i + 1,
                "content": doc.page_content,
                "source_type": SOURCE_TYPES.get(source_type, source_type),
                "file_name": doc.metadata.get("file_name", "N/A"),
                "source": doc.metadata.get("source", "N/A"),
                "metadata": doc.metadata,
            })
        return results
