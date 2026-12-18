from typing import Dict, List
from collections import Counter
from math import log as ln
from src.models import BM25Metadata, IndexedChunk


class Bm25_Indexer:
    def bm25_indexer(self, indexed_chunks: List[IndexedChunk]) -> BM25Metadata:

        if not indexed_chunks:
            raise ValueError("Cannot build BM25 metadata from an empty corpus")

        document_frequency: Counter[str] = Counter()
        document_length = 0
        for chunk in indexed_chunks:
            document_frequency.update(set(chunk.tokens))
            document_length += sum(chunk.tokens.values())

        avgdl: float = document_length / len(indexed_chunks)
        return BM25Metadata(
            total_documents=len(indexed_chunks),
            average_document_length=avgdl,
            document_frequency=dict(document_frequency),
        )

    def bm25_idf(self, bm25_meta_data: BM25Metadata) -> Dict[str, float]:
        idf_of_tokens: Dict[str, float] = {}
        for token, df in bm25_meta_data.document_frequency.items():
            idf_token = ln(1 + (
                bm25_meta_data.total_documents - df + 0.5) / (df + 0.5))
            idf_of_tokens[token] = idf_token
        return idf_of_tokens
