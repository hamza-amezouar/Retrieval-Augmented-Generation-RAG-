from src.chunking.chunker import MinimalObjectCreator
from src.indexing.indexer import Indexer
from src.indexing.bm25_indexer import Bm25_Indexer
import fire
import json
import os


class Main:
    def minimal_object_converter(self, chunks_objects):
        list_minimal_source = []
        for chunk in chunks_objects:
            list_minimal_source.append(chunk.__dict__)
        return list_minimal_source

    def write_data_in_file(self, path, data):
        with open(path, "w") as f:
            json.dump(data, f, indent=4)

    def index(self, max_chunk_size: int, data_directory: str) -> None:
        folder = "data/processed"
        minimal_object_creator = MinimalObjectCreator()
        minimal_sources = minimal_object_creator.get_minimal_objects(
            data_directory=data_directory, max_chunk_size=max_chunk_size
        )
        indexer = Indexer()
        indexed_chunks = indexer.indexed_chunks(minimal_sources)
        bm25_indexer = Bm25_Indexer()
        bm25_metadata = bm25_indexer.bm25_indexer(indexed_chunks)
        bm25_idf = bm25_indexer.bm25_idf(bm25_metadata)

        os.makedirs(folder, exist_ok=True)
        self.write_data_in_file(
            "data/processed/minimal_sources.json",
            self.minimal_object_converter(minimal_sources),
        )
        self.write_data_in_file(
            "data/processed/indexed_chunks.json",
            self.minimal_object_converter(indexed_chunks),
        )
        self.write_data_in_file(
            "data/processed/bm25_metadata.json",
            bm25_metadata.model_dump(mode="json")
        )
        self.write_data_in_file("data/processed/idf_scores.json", bm25_idf)
        print(
            f"\n\x1b[1m\x1b[33m"
            f"Ingestion Complet! Indexed {len(indexed_chunks)} "
            "chunks under\x1b[32m {folder}\x1b[0m \x1b[22m"
        )


if __name__ == "__main__":
    main = Main()
    fire.Fire(main)
