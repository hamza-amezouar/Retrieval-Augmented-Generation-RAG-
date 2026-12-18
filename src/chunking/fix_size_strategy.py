from typing import List
from src.models import ChunkData


class FixSize:

    """Split text into fixed-size chunks and track their character positions.

    Provides functionality for dividing text into consecutive chunks
    of a specified maximum size and assigning character indexes to
    each generated chunk.
    """

    def insert_indexes(
            self,
            merged_chunks: List[str])\
            -> List[ChunkData]:

        """Assign character positions to each chunk.

        Calculates the starting and ending character indexes of each chunk
        and returns the chunks with their corresponding positional metadata.

        Args:
            merged_chunks: A list of text chunks "
            "to annotate with character indexes.

        Returns:
            A list of ChunkData objects containing the chunk content and
            its corresponding character positions.
        """

        index = 0
        temp_content: str = ""
        final_chunks: List[ChunkData] = []

        for chunk in merged_chunks:

            temp_content += chunk
            docement: ChunkData = {
                "content": chunk,
                "first_character_index": index,
                "last_character_index": len(temp_content) - 1
            }

            index = len(temp_content)
            final_chunks.append(docement)

        return final_chunks

    def fixsize(
            self,
            text: str,
            max_size_chunk: int) -> List[ChunkData]:

        """Split text into fixed-size chunks.

        Divides the input text into consecutive chunks without exceeding
        the specified maximum chunk size, then assigns character indexes
        to each resulting chunk.

        Args:
            text: The input text to split into chunks.
            max_size_chunk: The maximum number of characters allowed per chunk.

        Returns:
            A list of ChunkData objects containing the generated chunks
            and their corresponding character positions.
        """

        merged_chunks = []
        chunks = ""

        for t in text:
            chunks += t
            if len(chunks) == max_size_chunk:
                merged_chunks.append(chunks)
                chunks = ""

        if chunks:
            merged_chunks.append(chunks)

        return self.insert_indexes(merged_chunks)
