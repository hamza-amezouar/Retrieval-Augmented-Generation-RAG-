import json
from src.models import RagDataset, StudentSearchResults


class Evaluate:

    def get_data_from_student_result(self, student_result):
        for data in student_result.search_results:
            yield {"question_id": data.question_id,
                   "retrieved_sources": data.retrieved_sources}

    def get_dataset_by_id(self, question_id: str, dataset):
        sources = next((source.sources
                       for source in dataset.rag_questions
                       if source.question_id == question_id), None)
        return sources

    def is_overlap_definded(self, student_sources, dataset):
        answer_valid = 0
        for student_source in student_sources:
            if student_source.file_path == dataset.file_path:
                student_first_chracter = student_source.first_character_index
                student_last_chracter = student_source.last_character_index
                dataset_first_chracter = dataset.first_character_index
                dataset_last_chracter = dataset.last_character_index
                start_inter = max(
                    student_first_chracter, dataset_first_chracter)
                end_inter = max(
                    student_last_chracter, dataset_last_chracter)
                inter = end_inter - start_inter
                unoion = (
                    dataset_last_chracter - dataset_first_chracter) + \
                    (student_last_chracter - student_first_chracter) - inter
                overlap = inter / unoion
                if overlap >= 0.05:
                    answer_valid += 1
                    break
        return answer_valid

    def run_moulinette(
            self, student_search_result_path, dataset_result):

        with open(dataset_result, "r") as f:
            dataset_file = json.load(f)
            dataset = RagDataset(**dataset_file)

        with open(student_search_result_path, "r") as f:
            student_result_file = json.load(f)
            student_result = StudentSearchResults(**student_result_file)

        recall = {
            "recall@1": 0.0, "recall@3": 0.0, "recall@5": 0.0, "recall@10": 0.0}
        
        recall_indexes = {
            "recall@1": 1, "recall@3": 3, "recall@5": 5, "recall@10": 10}

        student_generator = self.get_data_from_student_result(student_result)
        while True:
            current_student_data = next(student_generator, None)
            if not current_student_data:
                break

            question_id = current_student_data["question_id"]
            student_sources = current_student_data["retrieved_sources"]

            dataset_sources = self.get_dataset_by_id(
                question_id, dataset)

            if not dataset_sources:
                raise KeyError(f"The question_id {question_id}:"
                        "found in the student data could not be found in the original dataset.")

            for data in dataset_sources:
                for k, index in recall_indexes.items():
                    answers_valid = self.is_overlap_definded(student_sources[:index], data)
                    if answers_valid != 0:
                        recall[k] += len(dataset_sources) / answers_valid

        if "code" in dataset_result:
            if recall["recall@5"] >= 50:
                print("\n\x1b[1m\x1b[32mStudent data is valid: "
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


obj = Evaluate()
obj.run_moulinette(
    "data/output/search_results/dataset_docs_public.json",
    "data/datasets_public/public/AnsweredQuestions/dataset_docs_public.json")






# (rag) hamezoua@c2r3p5 ~/rag (main)> uv run python3 -m src.evaluation.evaluation

# Student data is valid: True
# Totale number of questions: 99
# Totale number of questions: 99


# Evaluation Result
# ==========================================
# recall@1: 0.576 (57.6%)
# recall@3: 0.778 (77.8%)
# recall@5: 0.828 (82.8%)
# recall@10: 0.848 (84.8%)
# (rag) hamezoua@c2r3p5 ~/rag (main)> uv run python3 -m src.evaluation.evaluation

# Student data is valid:True
# Totale number of questions: 100
# Totale number of questions: 100


# Evaluation Result
# ==========================================
# recall@1: 0.700 (70.0%)
# recall@3: 0.870 (87.0%)
# recall@5: 0.910 (91.0%)
# recall@10: 0.980 (98.0%)
# (rag) hamezoua@c2r3p5 ~/rag (main)> 
