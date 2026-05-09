"""Hybrid retrieval index for research paper chunks"""

import re
from typing import List, Dict, Optional

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from src.openai_utils import embed_texts
from src.config import (
    BAD_RETRIEVAL_SECTIONS,
    FIELD_SECTION_PREFERENCES,
    DENSE_WEIGHT,
    BM25_WEIGHT,
    SECTION_WEIGHT,
)


def tokenize(text: str) -> List[str]:
    """
    Tokenize text into lowercase alphanumeric terms for BM25 retrieval

    Args:
        text: Input text

    Returns:
        list[str]: Token list
    """
    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    """
    Normalize a score array to the range 0 to 1

    Args:
        scores: NumPy array of raw scores

    Returns:
        np.ndarray: Normalized scores
    """
    if len(scores) == 0:
        return scores

    min_score = float(np.min(scores))
    max_score = float(np.max(scores))

    if max_score - min_score < 1e-9:
        return np.ones_like(scores)

    return (scores - min_score) / (max_score - min_score)


class PaperRAGIndex:
    """
    Hybrid retrieval index for research paper chunks

    This index combines dense embedding retrieval, BM25 keyword retrieval, and section-based boosting to rank paper chunks for structured summaries
    """

    def __init__(self):
        """Initialize an empty retrieval index"""
        self.index = None
        self.metadata: List[Dict] = []
        self.dimension = None
        self.bm25 = None
        self.tokenized_corpus = []

    def build(self, paper_records: List[Dict]) -> None:
        """
        Build FAISS and BM25 indexes from processed paper chunks

        Args:
            paper_records: List of processed paper dictionaries containing chunks

        Raises:
            ValueError: If no valid chunks or embeddings are available
        """
        all_texts = []
        all_meta = []

        for paper in paper_records:
            for chunk in paper["chunks"]:
                section = chunk.get("section", "unknown")

                if section in BAD_RETRIEVAL_SECTIONS:
                    continue

                text = chunk["text"].strip()

                if not text:
                    continue

                all_texts.append(text)

                all_meta.append({
                    "paper_name": paper["paper_name"],
                    "chunk_id": chunk["chunk_id"],
                    "page_number": chunk.get("page_number", "unknown"),
                    "section": section,
                    "text": text,
                })

        if not all_texts:
            raise ValueError("No valid chunks were available for retrieval")

        embeddings = embed_texts(all_texts)

        if not embeddings:
            raise ValueError("No embeddings were created.")

        vectors = np.array(embeddings, dtype="float32")
        faiss.normalize_L2(vectors)

        self.dimension = vectors.shape[1]
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(vectors)

        self.metadata = all_meta
        self.tokenized_corpus = [tokenize(text) for text in all_texts]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def get_section_boost(self, summary_field: str, section: str) -> float:
        """
        Get the section boost for a summary field and candidate chunk section

        Args:
            summary_field: Summary section being generated
            section: Section label assigned to the candidate chunk

        Returns:
            float: Section preference boost
        """
        preferences = FIELD_SECTION_PREFERENCES.get(summary_field, {})
        return preferences.get(section, 0.0)

    def search(
        self,
        query: str,
        k: int = 8,
        paper_name: Optional[str] = None,
        summary_field: Optional[str] = None,
    ) -> List[Dict]:
        """
        Retrieve top-ranked chunks for a query

        Ranking combines dense semantic similarity, BM25 keyword score, and section boost.

        Args:
            query: Retrieval query
            k: Number of chunks to return
            paper_name: Optional paper name filter
            summary_field: Optional summary field used for section boosting

        Returns:
            list[dict]: Ranked retrieved chunks with retrieval scores
        Raises:
            ValueError: If the FAISS index has not been built
        """
        if self.index is None:
            raise ValueError("FAISS index has not been built")

        query_embedding = embed_texts([query])

        if not query_embedding:
            return []

        query_vector = np.array(query_embedding, dtype="float32")
        faiss.normalize_L2(query_vector)

        candidate_count = min(max(k * 8, 30), len(self.metadata))

        dense_scores, dense_indices = self.index.search(
            query_vector,
            candidate_count
        )

        dense_scores = dense_scores[0]
        dense_indices = dense_indices[0]

        query_tokens = tokenize(query)

        bm25_all_scores = np.array(
            self.bm25.get_scores(query_tokens),
            dtype="float32"
        )

        bm25_norm_scores = normalize_scores(bm25_all_scores)
        dense_norm_scores = normalize_scores(dense_scores)

        results = []

        for dense_rank, idx in enumerate(dense_indices):
            if idx == -1:
                continue

            item = dict(self.metadata[idx])

            if paper_name is not None and item["paper_name"] != paper_name:
                continue

            if item.get("section") in BAD_RETRIEVAL_SECTIONS:
                continue

            dense_score = float(dense_scores[dense_rank])
            dense_norm = float(dense_norm_scores[dense_rank])

            bm25_score = float(bm25_all_scores[idx])
            bm25_norm = float(bm25_norm_scores[idx])

            section_boost = 0.0

            if summary_field:
                section_boost = self.get_section_boost(
                    summary_field,
                    item.get("section", "unknown")
                )

            # Combined score balances semantic match, keyword match, and section fit
            final_score = (
                DENSE_WEIGHT * dense_norm
                + BM25_WEIGHT * bm25_norm
                + SECTION_WEIGHT * section_boost
            )

            item["dense_score"] = dense_score
            item["dense_norm_score"] = dense_norm
            item["bm25_score"] = bm25_score
            item["bm25_norm_score"] = bm25_norm
            item["section_boost"] = section_boost
            item["score"] = float(final_score)

            results.append(item)

        results = sorted(
            results,
            key=lambda x: x["score"],
            reverse=True
        )

        return results[:k]