from typing import List, TypedDict
import uuid

from pydantic import BaseModel, Field


class ChunkData(TypedDict):
    content: str
    first_character_index: int
    last_character_index: int


class MinimalSource(BaseModel):
    file_path: str
    first_character_index: int
    last_character_index: int
    content: str = ""


class IndexedChunk(BaseModel):
    source: dict
    tokens: dict[str, int]
    document_length: int


class BM25Metadata(BaseModel):
    total_documents: int
    average_document_length: float
    document_frequency: dict[str, int]


class MinimalSearchResults(BaseModel):
    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class UnansweredQuestion(BaseModel):
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class StudentSearchResults(BaseModel):
    search_results: List[MinimalSearchResults]
    k: int


class MinimalAnswer(MinimalSearchResults):
    answer: str


class StudentSearchResultsAndAnswer(BaseModel):
    search_results: List[MinimalAnswer]
    k: int
