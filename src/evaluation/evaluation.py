import json
from src.models import RagDataset, StudentSearchResults


class Evaluate:

    def get_data_from_dataset(self, dataset):
        for data in dataset.rag_questions:
            yield {"question_id": data.question_id,
                   "sources": data.sources}

    def get_student_data_by_id(self, question_id: str, student_dataset):
        sources = next((source.retrieved_sources
                       for source in student_dataset.search_results
                       if source.question_id == question_id), None)
        return sources

    def is_overlap_definded(self, student_sources, dataset):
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
                    return True
        return False

    def run_moulinette(
            self, student_search_result_path, dataset_result):

        with open(dataset_result, "r") as f:
            dataset_file = json.load(f)
            dataset = RagDataset(**dataset_file)

        with open(student_search_result_path, "r") as f:
            student_result_file = json.load(f)
            student_result = StudentSearchResults(**student_result_file)

        recall = {
            "recall@1": 0, "recall@3": 0, "recall@5": 0, "recall@10": 0}
        
        recall_indexes = {
            "recall@1": 1, "recall@3": 3, "recall@5": 5, "recall@10": 10}

        dataset_generator = self.get_data_from_dataset(dataset)
        while True:
            current_data = next(dataset_generator, None)
            if not current_data:
                break

            question_id = current_data["question_id"]
            dataset_sources = current_data["sources"]
            student_sources = self.get_student_data_by_id(
                question_id, student_result)

            for data in dataset_sources:

                for k, index in recall_indexes.items():
                    if self.is_overlap_definded(student_sources[:index], data):
                        recall[k] += 1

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
    "data/output/search_results/dataset_code_public.json",
    "data/datasets_public/public/AnsweredQuestions/dataset_code_public.json")
