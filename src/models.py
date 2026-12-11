from typing import List

from pydantic import BaseModel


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

class StudentSearchResults(BaseModel):
    search_results: List[MinimalSearchResults]
    k: int
