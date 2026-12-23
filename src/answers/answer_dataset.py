import json
from pathlib import Path

from tqdm import tqdm
from src.models import (
    StudentSearchResults, MinimalAnswer, StudentSearchResultsAndAnswer)

from src.augmentation.context_augmenter import ContextAugmenter
from src.generation.load_model import QwenGenerator


class AnswerDataset(ContextAugmenter):
    def answer_dataset(
            self, student_search_results_path: str,
            save_directory: str) -> None:

        path = Path(save_directory)
        if path.is_file():
            raise FileNotFoundError(
                f"The directory '{save_directory}' most not be a file")

        if '/' != save_directory[-1]:
            save_directory += '/'

        if '/' in student_search_results_path:
            save_directory += student_search_results_path.split('/')[-1]

        else:
            save_directory += student_search_results_path

        with open(student_search_results_path, "r")as f:
            dataset = json.load(f)

        studen_search_object: \
            StudentSearchResults = StudentSearchResults(**dataset)

        minimal_answer = []
        qwen_generator = QwenGenerator()

        for student_data in tqdm(
            studen_search_object.search_results,
            desc="\x1b[1m\x1b[31msearch dataset\x1b[0m\x1b[0m",
                unit="answer"):

            prompt = self.build_augmented_prompt(
                student_data.question, student_data.retrieved_sources)

            response = qwen_generator.generate_response(prompt)
            minimal_answer.append(MinimalAnswer(
                answer=response, question_id=student_data.question_id,
                question=student_data.question,
                retrieved_sources=student_data.retrieved_sources))

        student_search_results_and_answer_object = (
            StudentSearchResultsAndAnswer(
                search_results=minimal_answer,
                k=studen_search_object.k))

        with open(save_directory, "w")as f:
            json.dump(
                student_search_results_and_answer_object.model_dump(),
                f, indent=4)
