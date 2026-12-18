from typing import Dict, List

from src.models import BM25Metadata, IndexedChunk
from src.indexing.bm25_indexer import Bm25_Indexer


class BM25Scorer:
    def bm25_scorer(
            self,
            indexed_chunks: List[IndexedChunk]) -> Dict[int, Dict[str, float]]:

        bm25_indexer: Bm25_Indexer = Bm25_Indexer()
        bm25_metadata: BM25Metadata = bm25_indexer.bm25_indexer(indexed_chunks)
        bm25_idf: Dict[str, float] = bm25_indexer.bm25_idf(bm25_metadata)

        i = 0
        bm25_scores: Dict[int, Dict[str, float]] = {}
        avgdl = bm25_metadata.average_document_length
        for index_chunck in indexed_chunks:
            dl = index_chunck.document_length
            for token, tf in index_chunck.tokens.items():
                token_idf = bm25_idf[token]
                tf_doc = tf * (1.5 + 1)
                token_tf = tf_doc / (tf + 1.5 * (1 - 0.75 + 0.75 * dl / avgdl))
                token_score = token_idf * token_tf
                if i in bm25_scores:
                    bm25_scores[i].update({token: token_score})
                else:
                    bm25_scores[i] = {token: token_score}
            i += 1
        return bm25_scores
