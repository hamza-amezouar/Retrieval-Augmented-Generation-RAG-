from typing import List
from tqdm import tqdm

from src.chunking.recursivecharactertextsplitter \
    import RecursiveCharacterTextSplitter
from src.chunking.fix_size_strategy import FixSize
from src.db.data_extractor import Read_Data_base
from src.models import MinimalSource
from pathlib import Path


class MinimalObjectCreator:
    def __init__(self):

        self.chunks_objects: List[MinimalSource] = []

    def creat_minimal_object(self, file_path, docement: list):

        for d in docement:
            my_object = MinimalSource(
                file_path=file_path,
                content=d["content"],
                first_character_index=d["first_character_index"],
                last_character_index=d["last_character_index"],
            )

            self.chunks_objects.append(my_object)

    def get_minimal_objects(
        self, max_chunk_size: int, data_directory: str
    ) -> List[MinimalSource]:

        file_extractions = Read_Data_base(data_directory)
        data = file_extractions.READ_FILES_FROM_DATA_BASE()
        if not data:
            raise ValueError(
                f"a directory '{data_directory}'"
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
