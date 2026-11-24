class RecursiveCharacterTextSplitter:
    def __init__(self, MAX_SIZE, SEPARATORS):
        self.MAX_SIZE = MAX_SIZE
        self.SEPARATORS = SEPARATORS

    def __cut_text_by_separator(self, TXT: str) -> str:
        if not TXT:
            return ""

        sep = ""
        for SEPARATOR in self.SEPARATORS:
            if SEPARATOR != "":
                NEW_TXT = TXT.split(SEPARATOR)
            else:
                NEW_TXT = list(TXT)
            if len(NEW_TXT) != 1:
                sep = SEPARATOR
                break

        RESULT = []
        if sep != "":
            for chunk in NEW_TXT:
                if len(NEW_TXT) - 1 != len(RESULT):
                    chunk += sep
                RESULT.append(chunk)
            return RESULT
        else:
            return NEW_TXT


    def split_text(self, TXT: str) -> list:
        FINAL_CHUNKS = []
        CHUNKS = self.__cut_text_by_separator(TXT)

            
