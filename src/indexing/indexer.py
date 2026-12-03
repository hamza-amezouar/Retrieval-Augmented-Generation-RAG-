from typing import List
from tqdm import tqdm

from src.models import IndexedChunk, MinimalSource


class Indexer:
    def content_to_tokens_converter(self, content: str) -> List:
        if not content:
            return []
        all_chunks = content.split()
        tokens = {}
        for chunk in all_chunks:
            tokens[chunk] = all_chunks.count(chunk)
        return tokens

    def indexed_chunks(self, chunks_objects: List[MinimalSource]):

        index_chunks_objects: List[IndexedChunk] = []
        print()
        for chunk_object in tqdm(
            chunks_objects,
            desc="\x1b[1m\x1b[31mIndexing\x1b[0m\x1b[0m",
            unit=" chunk"
        ):
            tokens = self.content_to_tokens_converter(chunk_object.content)
            index_object = IndexedChunk(
                source=chunk_object.__dict__,
                tokens=tokens, document_length=len(tokens)
            )
            index_chunks_objects.append(index_object)
        return index_chunks_objects
