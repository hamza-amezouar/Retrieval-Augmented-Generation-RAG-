from pathlib import Path
from typing import Dict


class Read_Data_base:

    """Read and extract supported source files from a directory.

    Provides functionality for recursively discovering supported file
    types within a directory and loading their contents into memory
    for subsequent processing and indexing.
    """

    def __init__(self, PATH: str):

        """Initialize the data reader with a source directory.

        Args:
            PATH: The path to the directory containing the source files.
        """

        self.PATH = PATH

    def READ_FILES_FROM_DATA_BASE(self) -> dict[str, str]:

        """Recursively read supported files from the source directory.

        Discovers Python, Markdown, and plain text files within the
        configured directory and reads their contents.

        Returns:
            A dictionary mapping each file path to its corresponding
            text content.
        """

        p = Path(self.PATH)
        FILES_CONTENT: Dict[str, str] = {}
        for i in p.rglob('*'):
            if i.suffix in ['.py', '.md', '.txt']:
                FILES_CONTENT[f'{i}'] = i.read_text()
        return FILES_CONTENT
