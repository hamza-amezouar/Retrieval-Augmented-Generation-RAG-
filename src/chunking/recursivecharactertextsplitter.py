from typing import List
from src.models import ChunkData


class RecursiveCharacterTextSplitter:

    """Recursively split text into size-constrained chunks.

    Preserves text content using prioritized separators, merges adjacent
    chunks, and tracks their original character positions.
    """

    def get_separator(self, separators: List[str]) -> str:

        """Retrieve the highest-priority separator.

        Args:
            separators (list[str]): Ordered list of separators.

        Returns:
            str: First separator, or an empty string if none exist.
        """

        if separators:
            return separators[0]
        return ""

    def ft_splitter(self, text: str, sep: str) -> List[str]:

        """Split text while preserving separator occurrences.
        Args:
            text (str): Text to split.
            sep (str): Separator used to identify chunk boundaries.

        Returns:
            list[str]: Text chunks with separators retained.
        """

        chunk = ""
        chunker = []
        small_sep = ""
        for c in text:
            chunk += c
            small_sep = chunk[-len(sep):]
            if small_sep == sep:
                chunker.append(chunk)
                chunk = ""

        if chunk:
            chunker.append(chunk)
        return chunker

    def cut_text_to_chunks(
            self, text: str,
            separators: List[str],
            max_size: int) -> List[str]:

        """Split text while preserving separator occurrences.

        Args:
            text (str): Text to split.
            sep (str): Separator used to identify chunk boundaries.

        Returns:
            list[str]: Text chunks with separators retained.
        """

        if len(text) <= max_size:
            return [text]
        best_chunks = []
        current_sep = self.get_separator(separators)

        if current_sep:
            new_separator = separators.copy()
            new_separator.remove(current_sep)
            all_chunks = self.ft_splitter(text, current_sep)
            for chunk in all_chunks:
                if len(chunk) > max_size:
                    best_chunks.extend(
                        self.cut_text_to_chunks(chunk, new_separator, max_size)
                    )
                else:
                    best_chunks.append(chunk)
        else:
            chunk = ""
            for c in text:
                chunk += c
                if len(chunk) == max_size:
                    best_chunks.append(chunk)
                    chunk = ""
            if chunk:
                best_chunks.append(chunk)
        return best_chunks

    def merge_chunks(
            self, chunks: List[str],
            max_size: int) -> List[str]:

        """Merge adjacent chunks without exceeding the size limit.

        Args:
            chunks (list[str]): Ordered chunks within the size limit.
            max_size (int): Maximum merged chunk length in characters.

        Returns:
            list[str]: Merged chunks preserving the original text order.
        """

        merged_chunks: List[str] = []
        current_chunks = ""
        for chunk in chunks:
            if len(current_chunks) + len(chunk) <= max_size:
                current_chunks += chunk
            else:
                merged_chunks.append(current_chunks)
                current_chunks = chunk
        if current_chunks:
            merged_chunks.append(current_chunks)
        return merged_chunks

    def insert_indexes(
            self, merged_chunks: list
            ) -> List[ChunkData]:

        """Assign original character positions to consecutive chunks.

        Args:
            merged_chunks (list[str]): Ordered, contiguous text chunks.

        Returns:
            list[dict]: Chunks containing content and zero-based,
                inclusive start and end character indexes.
        """

        index = 0
        temp_content = ""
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

    def split_text(
            self, text: str,
            max_size: int
            ) -> List[ChunkData]:

        """Split text into indexed, size-constrained chunks.

        Prioritizes paragraph, newline, and space boundaries before
        falling back to character-level splitting.

        Args:
            text (str): Original text to process.
            max_size (int): Maximum chunk length in characters (positive).

        Returns:
            list[dict]: Chunks containing content, first_character_index,
                and last_character_index.
        """

        separators = ["\n\n", "\n", " ", ""]
        chunks_splitter = self.cut_text_to_chunks(text, separators, max_size)
        merged_chunks = self.merge_chunks(chunks_splitter, max_size)
        docemenent = self.insert_indexes(merged_chunks)
        return docemenent
