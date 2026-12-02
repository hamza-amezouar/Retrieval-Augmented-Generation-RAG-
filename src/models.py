from pydantic import BaseModel
from typing import List
import uuid

class MinimalSource(BaseModel):
    file_path: str
    content : str
    first_character_index: int
    last_character_index: int

class IndexedChunk(BaseModel):
    source: dict
    tokens: dict[str, int]
    document_length: int

class BM25Metadata(BaseModel):
    total_documents: int
    average_document_length: float
    document_frequency: dict[str, int]