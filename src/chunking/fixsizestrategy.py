class FixSize():

    def insert_indexes(self, merged_chunks: list):
        index = 0
        temp_content = ""
        temp_chunk = ""
        final_chunks = []
        for chunk in merged_chunks:
            docement = {}
            temp_content += chunk
            temp_chunk = chunk
            docement["content"] = chunk
            docement["first_character_index"] = index 
            docement["last_character_index"] = len(temp_content) - 1
            index = len(temp_content)
            final_chunks.append(docement)
        return final_chunks

    def fixsize(self,text: str, max_size_chunk: int):
        merged_chunks = []
        chunks = ""
        for t in text:
            chunks += t
            if len(chunks) == max_size_chunk:
                merged_chunks.append(chunks)
                chunks = ""
        if chunks:
            merged_chunks.append(chunks)
        return self.insert_indexes(merged_chunks)