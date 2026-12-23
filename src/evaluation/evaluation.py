import json
from typing import Any, Generator, List
from src.models import (MinimalSource,
                        RagDataset, StudentSearchResults)


class Evaluate:

    """Evaluate document retrieval performance using predefined RAG datasets.

    Provides functionality for validating student retrieval results against
    ground-truth source documents, measuring source overlap, and calculating
    Recall@K metrics to assess retrieval quality.
    """

    def get_data_from_student_result(
            self, student_result: StudentSearchResults
            ) -> Generator[Any, Any, Any]:

        """Extract retrieval results from student search results.

        Iterates over the search results and yields the question identifier
        along with its corresponding retrieved source documents.

        Args:
            student_result: The validated student search results.

        Yields:
            A dictionary containing "
            "the question identifier and retrieved sources.
        """

        for data in student_result.search_results:
            yield {"question_id": data.question_id,
                   "retrieved_sources": data.retrieved_sources}

    def get_dataset_by_id(
            self, question_id: str,
            rag_questions: List
            ) -> List[MinimalSource] | None:

        """Retrieve ground-truth source documents for a specific question.

        Searches the original RAG dataset for the question matching the
        provided identifier and returns its associated source documents.

        Args:
            question_id: The unique identifier of the question.
            rag_questions: The list of questions from the original RAG dataset.

        Returns:
            A list of MinimalSource objects if the question is found,
            otherwise None.
        """

        sources = next((source.sources
                       for source in rag_questions
                       if source.question_id == question_id), None)
        return sources

    def is_overlap_definded(
            self, student_sources: List[MinimalSource],
            dataset: MinimalSource) -> int:

        """Determine whether retrieved and "
        "ground-truth sources overlap sufficiently.

        Compares source file paths and character positions to calculate
        the Intersection over Union (IoU) between retrieved and ground-truth
        document chunks. Considers a match valid when the overlap reaches
        the defined threshold.

        Args:
            student_sources: The retrieved source documents from the student.
            dataset: The ground-truth source document.

        Returns:
            1 if at least one retrieved source satisfies the overlap threshold,
            otherwise 0.
        """

        for student_source in student_sources:
            if student_source.file_path == dataset.file_path:
                student_first_chracter = student_source.first_character_index
                student_last_chracter = student_source.last_character_index
                dataset_first_chracter = dataset.first_character_index
                dataset_last_chracter = dataset.last_character_index
                start_inter = max(
                    student_first_chracter, dataset_first_chracter)
                end_inter = min(
                    student_last_chracter, dataset_last_chracter)
                inter = end_inter - start_inter
                unoion = (
                    dataset_last_chracter - dataset_first_chracter) + \
                    (student_last_chracter - student_first_chracter) - inter
                overlap = inter / unoion
                if overlap >= 0.05:
                    return 1
        return 0

    def run_moulinette(
            self, student_search_result_path: str,
            dataset_result: str) -> None:

        """Evaluate student retrieval results against a reference RAG dataset.

        Loads and validates the reference dataset and student search results,
        matches questions using their identifiers, evaluates retrieved sources
        against ground-truth documents, and calculates Recall@1, Recall@3,
        Recall@5, and Recall@10.

        Also determines whether the student retrieval results satisfy
        the dataset-specific validation threshold and displays the
        evaluation metrics.

        Args:
            student_search_result_path: Path to the JSON file containing
                student retrieval results.
            dataset_result: Path to the original reference RAG dataset.
        """

        with open(dataset_result, "r") as f:
            dataset_file = json.load(f)
            dataset = RagDataset(**dataset_file)

        with open(student_search_result_path, "r") as f:
            student_result_file = json.load(f)
            student_result = StudentSearchResults(**student_result_file)

        recall = {
            "recall@1": 0.0, "recall@3": 0.0,
            "recall@5": 0.0, "recall@10": 0.0}

        recall_indexes = {
            "recall@1": 1, "recall@3": 3, "recall@5": 5, "recall@10": 10}

        student_generator = self.get_data_from_student_result(student_result)
        while True:
            current_student_data = next(student_generator, None)
            if not current_student_data:
                break

            question_id = current_student_data["question_id"]
            student_sources = current_student_data["retrieved_sources"]

            dataset_sources: List[MinimalSource] | None = (
                self.get_dataset_by_id(question_id, dataset.rag_questions))

            if not dataset_sources:
                raise KeyError(
                    f"The question_id {question_id}:"
                    "found in the student data "
                    "could not be found in the original dataset.")

            for data in dataset_sources:
                for k, index in recall_indexes.items():
                    answers_valid = self.is_overlap_definded(
                        student_sources[:index], data)
                    if answers_valid != 0:
                        recall[k] += answers_valid / len(dataset_sources)

        if "code" in dataset_result:
            if recall["recall@5"] >= 50:
                print("\n \x1b[1m\x1b[32mStudent data is valid: "
                      "True\x1b[0m\x1b[0m")
        elif "docs" in dataset_result:
            if recall["recall@5"] >= 80:
                print("\n\x1b[1m\x1b[32mStudent data is valid:"
                      "True\x1b[0m\x1b[0m")
        else:
            print("\x1b[1m\x1b[31mStudent data is invalid: "
                  "False\x1b[0m\x1b[0m")

        print("\x1b[1m\x1b[34mTotale number of questions: "
              f"{len(dataset.rag_questions)}\x1b[1m\x1b[0m")

        print("\x1b[1m\x1b[34mTotale number of questions: "
              f"{len(student_result.search_results)}\n\n\x1b[1m\x1b[0m")
        print("\x1b[1m\x1b[33mEvaluation Result\x1b[0m\x1b[0m")
        print("==========================================")
        for k, v in recall.items():
            print(f"\x1b[1m\x1b[34m{k}: {v / len(dataset.rag_questions):.3f} "
                  f"({v * 100 / len(dataset.rag_questions):.1f}"
                  "%)\x1b[0m\x1b[0m")
