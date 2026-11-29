class RecursiveCharacterTextSplitter:
    def __init__(self, max_size):
        self.max_size = max_size

    def get_separator(self, separators):
        if separators:
            return separators[0]
        return ""

    def ft_splitter(self, text, sep):
        chunk = ""
        chunker = []
        small_sep = ""
        for c in text:
            chunk += c
            small_sep = chunk[-len(sep):]
            if small_sep == sep:
                chunker.append(chunk)
                chunk = ""

        if chunk:
            chunker.append(chunk)
        return chunker

    def cut_text_to_chunks(self, text: str, separators: list):
        if len(text) <= self.max_size:
            return [text]
        best_chunks = []
        current_sep = self.get_separator(separators)
        
        if current_sep:
            new_separator = separators.copy()
            new_separator.remove(current_sep)
            all_chunks = self.ft_splitter(text, current_sep)
            for chunk in all_chunks:
                if len(chunk) > self.max_size:
                    best_chunks.extend(self.cut_text_to_chunks(chunk, new_separator))
                else:
                    best_chunks.append(chunk)
        else:
            chunk = ""
            for c in text:
                chunk += c
                if len(chunk) == self.max_size:
                    best_chunks.append(chunk)
                    chunk = ""
            if chunk:
                best_chunks.append(chunk)
        return best_chunks

    def merge_chunks(self, chunks: list):
        merged_chunks = []
        current_chunks = ""
        for chunk in chunks:
            if len(current_chunks) + len(chunk) <= self.max_size:
                current_chunks += chunk
            else:
                merged_chunks.append(current_chunks)
                current_chunks = chunk
        if current_chunks:
            merged_chunks.append(current_chunks)
        return merged_chunks

    def insert_indexes(self, merged_chunks: list):
        index = 0
        temp_content = ""
        final_chunks = []
        for chunk in merged_chunks:
            docement = {}
            temp_content += chunk
            docement["content"] = chunk
            docement["first_character_index"] = index 
            docement["last_character_index"] = len(temp_content) - 1
            index = len(temp_content)
            final_chunks.append(docement)
        return final_chunks


    def split_text(self, text, separators):
        chunks_splitter = self.cut_text_to_chunks(text, separators)
        merged_chunks = self.merge_chunks(chunks_splitter)
        docemenent = self.insert_indexes(merged_chunks)
        return docemenent
