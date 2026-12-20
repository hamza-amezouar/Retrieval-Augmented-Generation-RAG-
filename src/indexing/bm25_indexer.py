from typing import Dict, List
from collections import Counter
from math import log as ln
from src.models import BM25Metadata, IndexedChunk


class Bm25_Indexer:

    """Build BM25 metadata and calculate inverse document frequency scores.

    Provides functionality for generating corpus-level BM25 statistics
    and computing IDF scores for tokens across indexed documents.
    """

    def bm25_indexer(self, indexed_chunks: List[IndexedChunk]) -> BM25Metadata:

        """Generate BM25 metadata from indexed chunks.
        Calculates the total number of documents, average document length,
        and document frequency for each unique token in the corpus.

        Args:
            indexed_chunks: "
            "A list of indexed chunks containing token frequencies.

        Returns:
            BM25Metadata containing the corpus-level statistics required
            for BM25 scoring.

        Raises:
            ValueError: If the indexed chunks list is empty.
        """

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

        """Calculate inverse document frequency scores for corpus tokens.

        Computes the IDF score of each token using its document frequency
        and the total number of documents in the corpus.

        Args:
            bm25_meta_data: BM25 metadata containing document frequencies
                and the total number of documents.

        Returns:
            A dictionary mapping each token to its IDF score.
        """

        idf_of_tokens: Dict[str, float] = {}
        for token, df in bm25_meta_data.document_frequency.items():
            idf_token = ln(1 + (
                bm25_meta_data.total_documents - df + 0.5) / (df + 0.5))
            idf_of_tokens[token] = idf_token
        return idf_of_tokens
