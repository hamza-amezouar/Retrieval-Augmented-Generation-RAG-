from pydantic import BaseModel
from typing import List
import uuid

class MinimalSource(BaseModel):
    file_path: str
    content : str
    first_character_index: int
    last_character_index: int
