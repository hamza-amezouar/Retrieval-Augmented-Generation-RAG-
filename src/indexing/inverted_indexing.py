from typing import Dict, List

from src.models import IndexedChunk


class InvertedIndex:
    def inverted_index(self, document_frequency: Dict[str, int], indexed_chunks: List[IndexedChunk]):
        inverted_i: Dict = {}
        i = 0
        for indexed in indexed_chunks:
            for token, value in indexed.tokens.items():
                if token in inverted_i:
                    inverted_i[token].update({i: value})
                else:
                    inverted_i[token] = {i: value}
            i += 1
        return inverted_i

        
