from pathlib import Path
from typing import Dict


class Read_Data_base:
    def __init__(self, PATH: str):
        self.PATH = PATH

    def READ_FILES_FROM_DATA_BASE(self) -> dict[str, str]:
        p = Path(self.PATH)
        FILES_CONTENT: Dict[str, str] = {}
        for i in p.rglob('*'):
            if i.suffix in ['.py', '.md', '.txt']:
                FILES_CONTENT[f'{i}'] = i.read_text()
        return FILES_CONTENT
