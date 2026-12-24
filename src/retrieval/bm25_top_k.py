import json
import os
from pathlib import Path
from typing import Dict, List
from pydantic import ValidationError

from tqdm import tqdm
from src.models import (
    MinimalSearchResults,
    MinimalSource, RagDataset,
    StudentSearchResults)


class BM25Top_k:

    """Retrieve the most relevant document chunks using BM25 scores.

    Provides functionality for query preprocessing, tokenization,
    document ranking, and retrieval of the top-k most relevant
    source chunks. Also supports evaluating retrieval performance
    across an entire RAG dataset and exporting search results.
    """

    def tokenizer_query(self, query: str) -> List[str]:

        """Tokenize and normalize a search query.

        Cleans the input query, splits it into individual tokens,
        removes stop words while preserving single-character tokens,
        and eliminates duplicate tokens.

        Args:
            query: The input search query.

        Returns:
            A list of unique, normalized query tokens.
        """

        content = self.clean_data(query)
        tokens = content.split()

        stop_words = {
                "i", "me", "my", "may", "myself",
                "we", "our", "ours", "ourselves",
                "you", "your", "yours", "yourself",
                "yourselves", "he", "him", "his",
                "himself", "she", "her", "hers",
                "herself", "it", "its", "itself",
                "they", "them", "their", "theirs",
                "themselves", "what", "which", "who",
                "whom", "this", "that", "these",
                "those", "am", "is", "are", "was",
                "were", "be", "been", "being", "have",
                "has", "had", "having", "do", "does",
                "did", "doing", "a", "an", "the", "and",
                "but", "if", "or", "because", "as",
                "until", "while", "of", "at", "by", "for",
                "with", "about", "against", "between",
                "into", "through", "during", "before",
                "after", "above", "below", "to", "from",
                "up", "down", "in", "out", "on", "off", "over",
                "under", "again", "further", "then", "once",
                "here", "there", "when", "where", "why",
                "how", "all", "any", "both", "each", "few",
                "more", "most", "other", "some", "such",
                "no", "nor", "not", "only", "own", "same", "so",
                "than", "too", "very", "s", "t", "can",
                "will", "just", "don", "should", "now"
            }
        new_list = []
        for token in tokens:

            if not token.lower() in stop_words or len(token) == 1:
                new_list.append(token.lower())

        return list(set((new_list)))

    def clean_data(self, text: str) -> str:

        """Normalize text by replacing non-alphanumeric characters with spaces.

        Preserves alphanumeric characters and separates tokens by replacing
        punctuation and other non-alphanumeric characters with whitespace.

        Args:
            text: The input text to normalize.

        Returns:
            The normalized text.
        """

        res = ""
        for char in text:
            if char.isalnum():
                res += char
            else:
                res += " "
        return res

    def calculate_chunk_score(
            self, query: str, top_k: int) -> List[MinimalSource]:

        """Retrieve the top-k most relevant chunks for a search query.

        Loads precomputed BM25 scores and minimal source metadata,
        calculates the relevance score of each candidate chunk based
        on query token matches, and returns the highest-ranked sources.

        Args:
            query: The search query used to retrieve relevant chunks.
            top_k: The maximum number of relevant chunks to retrieve.

        Returns:
            A list of MinimalSource objects ranked by their relevance scores.

        Raises:
            ValidationError: If a retrieved source does not match the
                MinimalSource model schema.
        """

        with open("data/processed/bm25_score.json", "r")as f:
            bm25_metadata = json.load(f)

        if not bm25_metadata:
            raise ValueError(
                "Cannot perform the search: the BM25 scores file \n"
                "'data/processed/bm25_score.json' is empty. \n"
                "Required data is missing to complete the search."
            )
        with open("data/processed/minimal_source.json", "r")as f:
            minimalsource = json.load(f)

        if not minimalsource:
            raise ValueError(
                "Cannot complete the search: the required source data \n"
                "is missing. The file 'data/processed/minimal_source.json'"
                " is empty."
            )
        scores: Dict[str, float] = {}
        tokens = self.tokenizer_query(query)
        for token in tokens:
            for index, data in bm25_metadata.items():
                if token in data:
                    if index in scores:
                        scores[index] += bm25_metadata[f"{index}"][token]
                    else:
                        scores[index] = bm25_metadata[f"{index}"][token]

        best_k = [
            int(k)
            for k, v in sorted(
                scores.items(),
                key=lambda item: item[1],
                reverse=True)[:top_k]]

        best_minimal_sources: List[MinimalSource] = []

        try:
            for index in best_k:
                minimal_object = MinimalSource(**minimalsource[index])
                best_minimal_sources.append(minimal_object)

        except IndexError:
            print(
                "Cannot retrieve the selected chunk: \n"
                f"the index {index} is out of range \n"
                "for 'data/processed/minimal_source.json'. \n"
                "The BM25 results may reference a chunk that does not exist."
            )
        except ValidationError as e:
            print(f"{e.errors()}")
            exit(1)

        return best_minimal_sources

    def calculate_database_score(
            self, dataset_path: str, save_directory: str, top_k: int) -> None:

        """Generate and export retrieval results for an entire RAG dataset.

        Loads and validates the input dataset, retrieves the top-k most
        relevant source chunks for each question using precomputed BM25
        scores, and exports the results as StudentSearchResults in JSON format.

        Args:
            dataset_path: Path to the input RAG dataset JSON file.
            save_directory: "
            "Directory where the retrieval results will be saved.
            top_k: The maximum number "
            "of source chunks to retrieve per question.

        Raises:
            FileNotFoundError: If the dataset or required BM25 data files
                cannot be found.
            ValidationError: If the input dataset does not match the
                RagDataset model schema.
        """

        os.makedirs(save_directory, exist_ok=True)
        path = Path(dataset_path)

        if not path.is_file():
            raise FileNotFoundError(f"File does not exist: {path}")

        try:
            with open(dataset_path, "r")as f:
                dataset = json.load(f)

            with open("data/processed/bm25_score.json", "r")as f:
                bm25_metadata = json.load(f)

            with open("data/processed/minimal_source.json", "r")as f:
                minimalsource = json.load(f)
        except FileNotFoundError as e:
            print(e)
            exit(1)

        try:
            dataset_obj = RagDataset(**dataset)
        except ValidationError as e:
            print(f"{e.errors()[0]['loc']}: {e.errors()[0]['msg']}")
            exit(1)

        if save_directory[-1] != "/":
            save_directory += '/'
        if '/' in dataset_path:
            save_directory += dataset_path.split('/')[-1]
        else:
            save_directory += dataset_path

        minimal_search_results = []
        for data in tqdm(dataset_obj.rag_questions,
                         desc="\x1b[1m\x1b[31msearch dataset\x1b[0m\x1b[0m",
                         unit=" rag_questions"):

            scores: Dict[int, float] = {}
            question = data.question
            question_id = data.question_id
            tokens = self.tokenizer_query(question)

            for token in tokens:
                for index, value in bm25_metadata.items():
                    if token in value:
                        if index in scores:
                            scores[index] += bm25_metadata[f"{index}"][token]
                        else:
                            scores[index] = bm25_metadata[f"{index}"][token]
            best_k = [
                int(k)
                for k, v in sorted(
                    scores.items(),
                    key=lambda item: item[1],
                    reverse=True)[:top_k]]

            best_minimal_sources = []
            for index in best_k:
                best_minimal_sources.append(
                    MinimalSource(**minimalsource[index]))

            minimal_search_results.append(
                MinimalSearchResults(
                    question_id=question_id, question=question,
                    retrieved_sources=best_minimal_sources))

        student_search_results_object = StudentSearchResults(
            search_results=minimal_search_results, k=top_k)

        try:

            with open(save_directory, "w")as f:
                json.dump(
                    student_search_results_object.model_dump(), f, indent=4)

        except FileNotFoundError:
            print(f"file not found error {save_directory}")
            exit()
        print(f"\nSaved student_search_results to '{save_directory}'")
