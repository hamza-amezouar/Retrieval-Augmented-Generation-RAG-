from pydantic import BaseModel , Field
from typing import List
import uuid

class MinimalSource():
    def __init__(self, file_path, content, first_character_index, last_character_index):
        self.file_path: str = file_path
        self.content : str = content
        self.first_character_index: int = first_character_index
        self.last_character_index: int = last_character_index


class UnansweredQuestion(BaseModel):
    question_id: str = Field(default_factory=lambda:
    str(uuid.uuid4()))
    question: str

class AnsweredQuestion(UnansweredQuestion):
    sources: List[MinimalSource]
    answer: str 