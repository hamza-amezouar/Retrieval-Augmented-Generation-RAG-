from typing import List
from tqdm import tqdm

from src.chunking.recursivecharactertextsplitter \
    import RecursiveCharacterTextSplitter
from src.chunking.fix_size_strategy import FixSize
from src.db.data_extractor import Read_Data_base
from src.models import MinimalSource, ChunkData
from pathlib import Path


class MinimalObjectCreator:

    """Create and manage minimal source objects from extracted files.

    Responsible for processing extracted file contents, splitting them
    into chunks using the appropriate chunking strategy, and converting
    the resulting chunks into MinimalSource objects with their
    corresponding file paths and character positions.
    """

    def __init__(self) -> None:
        """Initialize the minimal object creator.

        Creates an empty collection to store the "
        "generated MinimalSource objects.
        """

        self.chunks_objects: List[MinimalSource] = []

    def creat_minimal_object(
            self,
            file_path: str,
            docement: List[ChunkData]
            ) -> None:

        """Convert document chunks into MinimalSource objects.

        Creates a MinimalSource instance for each chunk using its content,
        file path, and character position metadata, then stores the
        generated objects in the internal collection.

        Args:
            file_path: The path of the source file.
            docement: A list of chunks containing text and character indexes.
        """

        for d in docement:
            content: str = d["content"]
            first_character_index: int = d["first_character_index"]
            last_character_index: int = d["last_character_index"]

            minimal_source = MinimalSource(
                file_path=file_path,
                content=content,
                first_character_index=first_character_index,
                last_character_index=last_character_index,
            )

            self.chunks_objects.append(minimal_source)

    def get_minimal_objects(
        self, max_chunk_size: int,
            data_directory: str) -> List[MinimalSource]:

        """Extract, chunk, and convert source files into minimal objects.

        Reads supported files from the specified data directory, applies
        fixed-size chunking to Python files and recursive character splitting
        to other supported file types, then creates and returns the
        corresponding MinimalSource objects.

        Args:
            max_chunk_size: The maximum allowed size for each chunk.
            data_directory: The directory containing the source files.

        Returns:
            A list of MinimalSource objects representing the generated chunks.
        """

        file_extractions = Read_Data_base(data_directory)
        data = file_extractions.READ_FILES_FROM_DATA_BASE()

        if not data:
            raise ValueError(
                f"a directory '{data_directory}' "
                "has not any files to indexing")

        recursive_chancker = RecursiveCharacterTextSplitter()
        fix_size_chunker = FixSize()
        for file_path, content in tqdm(
            data.items(),
            desc="\x1b[1m\x1b[31mChunking\x1b[0m\x1b[0m",
                unit=" file"):

            if Path(file_path).suffix == ".py":
                docement = fix_size_chunker.fixsize(content, max_chunk_size)

            else:
                docement = recursive_chancker.split_text(
                    content,
                    max_chunk_size)

            self.creat_minimal_object(file_path, docement)

        return self.chunks_objects
