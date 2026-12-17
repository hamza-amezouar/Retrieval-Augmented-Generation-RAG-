from src.chunking.chunker import MinimalObjectCreator
from src.indexing.indexer import Indexer
from src.indexing.bm25_scorer import BM25Scorer
from src.retrieval.bm25_top_k import BM25Top_k
from src.answers.answer_dataset import AnswerDataset
import fire
import json
import os


class Main:
    def minimal_object_converter(self, chunks_objects):
        if not chunks_objects:
            return
        list_minimal_source = []
        for chunk in chunks_objects:
            list_minimal_source.append(chunk.__dict__)
        return list_minimal_source

    def write_data_in_file(self, path, data):
        if not path or not data:
            return

        with open(path, "w") as f:
            json.dump(data, f, indent=4)

    def index(self, max_chunk_size: int, data_directory: str) -> None:

        if max_chunk_size <= 0:
            raise ValueError(
                "max_chunk_size must be greater than or equal to 1")
        if not data_directory:
            raise ValueError(
                "data_directory must not be empty")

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

        self.write_data_in_file(
            "data/processed/bm25_score.json", bm_25_score)

        self.write_data_in_file(
            "data/processed/minimal_source.json",
            self.minimal_object_converter(minimal_sources))

        print(f"\nIngestion complete! Indices saved under {folder}")

    def search(self, query: str, k: int):
        if not query:
            raise ValueError("query must not be empty")
        if k <= 0:
            raise ValueError("k must be greater than or equal to 1")
        bm25_score = BM25Top_k()
        top_k = bm25_score.calculate_chunk_score(query, k)
        for k in top_k:

            print(f'{k.file_path} [{k.first_character_index},'
                  f' {k.last_character_index}]')

    def search_dataset(self, dataset_path, k, save_directory):

        if not dataset_path or not save_directory:
            raise ValueError(
                "dataset_path and save_directory must not be empty")

        if k <= 0:
            raise ValueError("k must be greater than or equal to 1")

        search_dataset_object = BM25Top_k()

        search_dataset_object.calculate_database_score(
            dataset_path, save_directory, k)

    def answer(self, query: str, k: int):

        if not query:
            raise ValueError("query must not be empty")

        if k <= 0:
            raise ValueError("k must be greater than or equal to 1")

        from src.augmentation.context_augmenter import ContextAugmenter
        from src.generation.load_model import QwenGenerator

        context_args = ContextAugmenter()
        prompt = context_args.context_augmenter(query, k)
        generate_response_model = QwenGenerator()
        response = generate_response_model.generate_response(prompt)
        print(f"\nanswer:\n{response}\n")

    def answer_dataset(
            self,
            student_search_results_path: str,
            save_directory: str):

        if not student_search_results_path or not save_directory:
            raise ValueError(
                "student_search_results_path and"
                "save_directory must not be empty"
                )

        answer_dataset_object = AnswerDataset()
        answer_dataset_object.answer_dataset(
            student_search_results_path, save_directory)
        print(f"Saved student_search_results_and_answer to {save_directory}")


if __name__ == "__main__":
    main = Main()
    try:
        fire.Fire(main)
    except (json.decoder.JSONDecodeError,
            ValueError, KeyError,
            FileNotFoundError
            ) as e:
        print(e)
