from tqdm import tqdm

# from src.augmentation.context_augmenter import ContextAugmenter
# from src.generation.load_model import QwenGenerator
from src.chunking.chunker import MinimalObjectCreator
from src.indexing.indexer import Indexer
from src.indexing.bm25_scorer import BM25Scorer
from src.retrieval.bm25_top_k import BM25Top_k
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


        bm25_scorer = BM25Scorer()
        os.makedirs(folder, exist_ok=True)
        bm_25_score = bm25_scorer.bm25_scorer(indexed_chunks)
        self.write_data_in_file("data/processed/bm25_score.json", bm_25_score)
        self.write_data_in_file("data/processed/minimal_source.json", self.minimal_object_converter(minimal_sources))

    def search(self, query: str, k: int):
        bm25_score = BM25Top_k()
        top_k = bm25_score.calculate_chunk_score(query, k)
        for k in top_k:
            print(f'{k.file_path} [{k.first_character_index}, {k.last_character_index}]')

    def answer(self, query: str, k: int):
        context_args = ContextAugmenter()
        prompt = context_args.context_augmenter(query, k)
        generate_response_model = QwenGenerator()
        response = generate_response_model.generate_response(prompt)
        print(f"\nanswer:\n{response}\n")


        

if __name__ == "__main__":
    main = Main()
    fire.Fire(main)
