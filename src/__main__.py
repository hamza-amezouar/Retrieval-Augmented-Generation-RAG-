from typing import Dict, List

from src.chunking.chunker import MinimalObjectCreator
from src.indexing.indexer import Indexer
from src.indexing.bm25_scorer import BM25Scorer
from src.models import MinimalSource
from src.retrieval.bm25_top_k import BM25Top_k
from src.answers.answer_dataset import AnswerDataset
from src.evaluation.evaluation import Evaluate
import fire
import json
import os


class Main:

    """Provide the main entry point "
    "for the Retrieval-Augmented Generation system.

    Coordinates the complete RAG pipeline, including document ingestion,
    chunking, indexing, retrieval, context augmentation, response generation,
    dataset processing, and retrieval evaluation.

    Exposes the system functionalities through a command-line interface
    using Python Fire.
    """

    def minimal_object_converter(
            self,
            chunks_objects: List[MinimalSource]
            ) -> List[Dict[str, int | str]] | None:

        """Convert MinimalSource objects into serializable dictionaries.

        Transforms a list of MinimalSource instances into dictionaries
        containing their attributes for JSON serialization.

        Args:
            chunks_objects: The list of MinimalSource objects to convert.

        Returns:
            A list of dictionaries containing the source metadata,
            or None if the input list is empty.
        """

        if not chunks_objects:
            return None
        list_minimal_source = []
        for chunk in chunks_objects:
            list_minimal_source.append(chunk.__dict__)
        return list_minimal_source

    def write_data_in_file(
            self, path: str,
            data: List[Dict
                       [str, str | int]] | Dict[int, Dict[str, float]] | None
                       ) -> None:

        """Serialize and save data to a JSON file.

        Writes the provided data structure to the specified file path
        using JSON serialization with indentation for readability.

        Args:
            path: The destination file path.
            data: The data structure to serialize and save.
        """

        if not path or not data:
            return None

        with open(path, "w") as f:
            json.dump(data, f, indent=4)

    def index(self, max_chunk_size: int = 2000,
              data_directory: str = "data/raw/vllm-0.10.1") -> None:

        """Execute the document ingestion and indexing pipeline.

        Extracts source files, splits their contents into chunks,
        generates minimal source objects, builds indexed chunks,
        calculates BM25 scores, and saves the resulting indexing
        artifacts to the processed data directory.

        Args:
            max_chunk_size: The maximum allowed number of characters
                per chunk. Defaults to 2000.
            data_directory: The directory containing the source documents.

        Raises:
            ValueError: If the maximum chunk size is not positive or
                the data directory is empty.
        """

        if not isinstance(max_chunk_size, int) or max_chunk_size <= 0:
            raise ValueError(
                "max_chunk_size must be type "
                "int and greater than or equal to 1")

        if not data_directory:
            raise ValueError(
                "data_directory must be str and not be empty")

        folder = "data/processed"
        minimal_object_creator = MinimalObjectCreator()
        minimal_sources = minimal_object_creator.get_minimal_objects(
            data_directory=data_directory, max_chunk_size=max_chunk_size
        )
        indexer = Indexer()
        indexed_chunks = indexer.indexed_chunks(minimal_sources)

        bm25_scorer = BM25Scorer()
        bm_25_score = bm25_scorer.bm25_scorer(indexed_chunks)
        os.makedirs(folder, exist_ok=True)

        self.write_data_in_file(
            "data/processed/bm25_score.json", bm_25_score)

        self.write_data_in_file(
            "data/processed/minimal_source.json",
            self.minimal_object_converter(minimal_sources))

        print(f"\nIngestion complete! Indices saved under {folder}")

    def search(self, query: str, k: int) -> None:

        """Retrieve and display the most relevant document chunks.

        Uses BM25 retrieval to rank source chunks according to their
        relevance to the provided query and displays the top-k results
        with their file paths and character positions.

        Args:
            query: The search query used to retrieve relevant chunks.
            k: The maximum number of chunks to retrieve.

        Raises:
            ValueError: If the query is empty or k is not positive.
        """

        if not query:
            raise ValueError("query must not be empty")
        if not isinstance(k, int) or k <= 0:
            raise ValueError("k must be greater than or equal to 1")
        bm25_score = BM25Top_k()
        top_k = bm25_score.calculate_chunk_score(query, k)
        for search_k in top_k:

            print(f'{search_k.file_path} [{search_k.first_character_index},'
                  f' {search_k.last_character_index}]')

    def search_dataset(
            self, dataset_path: str = "data/datasets_public/public/"
            "UnansweredQuestions/dataset_docs_public.json",
            save_directory: str = "data/output/search_results",
            k: int = 10) -> None:

        """Execute batch retrieval across a RAG evaluation dataset.

        Processes each question in the specified dataset using BM25
        retrieval and exports the retrieved source documents to the
        configured output directory.

        Args:
            dataset_path: Path to the input RAG dataset JSON file.
            save_directory: Directory where the retrieval results are saved.
            k: The maximum number of source chunks to retrieve per question.

        Raises:
            ValueError: If the dataset path or output directory is empty,
                or k is not positive.
        """

        if not dataset_path or not save_directory:
            raise ValueError(
                "dataset_path and save_directory must not be empty")

        if not isinstance(k, int) or k <= 0:
            raise ValueError("k must be int nad greater than or equal to 1")

        search_dataset_object = BM25Top_k()

        search_dataset_object.calculate_database_score(
            dataset_path, save_directory, k)

    def answer(self, query: str, k: int) -> None:

        """Generate an answer using "
        "the Retrieval-Augmented Generation pipeline.

        Retrieves the most relevant document chunks, constructs an
        augmented prompt containing the retrieved context, generates
        a response using the Qwen language model, and displays the
        generated answer.

        Args:
            query: The user's question.
            k: The maximum number of source chunks to retrieve.

        Raises:
            ValueError: If the query is empty or k is not positive.
        """

        if not query:
            raise ValueError("query must not be empty")

        if not isinstance(k, int) or k <= 0:
            raise ValueError("k must be int and greater than or equal to 1")

        from src.augmentation.context_augmenter import ContextAugmenter
        from src.generation.load_model import QwenGenerator

        context_args = ContextAugmenter()
        prompt = context_args.context_augmenter(query, k)
        generate_response_model = QwenGenerator()
        response = generate_response_model.generate_response(prompt)
        print(f"\nanswer:\n{response}\n")

    def answer_dataset(
            self,
            student_search_results_path: str = "data/output/"
            "search_results/dataset_docs_public.json",
            save_directory: str = "data/output/search_results_and_answer"
            ) -> None:
        """Generate answers for questions in a retrieval results dataset.

        Processes the student search results, generates answers using
        the retrieved context, and saves the resulting question-answer
        pairs to the specified output directory.

        Args:
            student_search_results_path: Path to the JSON file containing
                the student retrieval results.
            save_directory: Directory where the generated answers are saved.
        """

        if not student_search_results_path or not save_directory:
            raise ValueError(
                "student_search_results_path and"
                "save_directory must not be empty"
                )

        answer_dataset_object = AnswerDataset()
        answer_dataset_object.answer_dataset(
            student_search_results_path, save_directory)
        print(f"Saved student_search_results_and_answer to {save_directory}")

    def evaluate(
        self,
        student_search_results_path: str = (
         "data/output/search_results/dataset_docs_public.json"),
        dataset_path: str = "data/datasets_public/public/"
            "AnsweredQuestions/dataset_docs_public.json") -> None:

        """Evaluate retrieval performance against a reference dataset.

        Loads the student search results and compares their retrieved
        source documents against the ground-truth sources in the reference
        dataset. Reports Recall@K metrics and determines whether the
        retrieval results satisfy the evaluation criteria.

        Args:
            student_search_results_path: Path to the JSON file containing
                the student retrieval results.
            dataset_path: Path to the original reference RAG dataset.
        """

        evaluate_object = Evaluate()
        evaluate_object.run_moulinette(
            student_search_results_path, dataset_path)


if __name__ == "__main__":
    main = Main()
    try:
        fire.Fire(main)
    except (json.decoder.JSONDecodeError,
            ValueError, KeyError,
            TypeError,
            AttributeError,
            FileNotFoundError,
            ModuleNotFoundError
            ) as e:
        print(e)
