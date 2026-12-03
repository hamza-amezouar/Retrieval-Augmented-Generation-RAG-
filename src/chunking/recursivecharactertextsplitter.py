class RecursiveCharacterTextSplitter:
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

    def cut_text_to_chunks(self, text: str, separators: list, max_size):
        if len(text) <= max_size:
            return [text]
        best_chunks = []
        current_sep = self.get_separator(separators)

        if current_sep:
            new_separator = separators.copy()
            new_separator.remove(current_sep)
            all_chunks = self.ft_splitter(text, current_sep)
            for chunk in all_chunks:
                if len(chunk) > max_size:
                    best_chunks.extend(
                        self.cut_text_to_chunks(chunk, new_separator, max_size)
                    )
                else:
                    best_chunks.append(chunk)
        else:
            chunk = ""
            for c in text:
                chunk += c
                if len(chunk) == max_size:
                    best_chunks.append(chunk)
                    chunk = ""
            if chunk:
                best_chunks.append(chunk)
        return best_chunks

    def merge_chunks(self, chunks: list, max_size):
        merged_chunks = []
        current_chunks = ""
        for chunk in chunks:
            if len(current_chunks) + len(chunk) <= max_size:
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

    def split_text(self, text, max_size):
        separators = ["\n\n", "\n", " ", ""]
        chunks_splitter = self.cut_text_to_chunks(text, separators, max_size)
        merged_chunks = self.merge_chunks(chunks_splitter, max_size)
        docemenent = self.insert_indexes(merged_chunks)
        return docemenent
