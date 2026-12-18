from typing import Dict, List
from tqdm import tqdm

from src.models import IndexedChunk, MinimalSource


class Indexer:
    def fillter_tokens(self, all_chunks: list) -> List[str]:
        stop_words = {
                "i", "me", "my", "may", "myself",
                "we", "our", "ours", "ourselves",
                "you", "your", "yours", "yourself",
                "yourselves", "he", "him", "his",
                "himself", "she", "her", "hers",
                "herself", "it", "its", "itself",
                "they", "them", "their", "theirs",
                "themselves", "what", "which", "who",
                "whom", "this", "that", "these",
                "those", "am", "is", "are", "was",
                "were", "be", "been", "being", "have",
                "has", "had", "having", "do", "does",
                "did", "doing", "a", "an", "the", "and",
                "but", "if", "or", "because", "as",
                "until", "while", "of", "at", "by", "for",
                "with", "about", "against", "between",
                "into", "through", "during", "before",
                "after", "above", "below", "to", "from",
                "up", "down", "in", "out", "on", "off", "over",
                "under", "again", "further", "then", "once",
                "here", "there", "when", "where", "why",
                "how", "all", "any", "both", "each", "few",
                "more", "most", "other", "some", "such",
                "no", "nor", "not", "only", "own", "same", "so",
                "than", "too", "very", "s", "t", "can",
                "will", "just", "don", "should", "now"
            }
        new_list = []
        for token in all_chunks:
            if not token.lower() in stop_words or len(token) == 1:
                new_list.append(token.lower())
        return new_list

    def clean_data(self, text: str) -> str:
        res = ""

        for char in text:
            if char.isalnum():
                res += char
            else:
                res += " "
        return res

    def content_to_tokens_converter(self, content: str) -> Dict[str, int]:
        if not content:
            return {}
        content = self.clean_data(content)
        all_tokens = content.split()
        new_tokens = self.fillter_tokens(all_tokens)
        tokens: Dict[str, int] = {}
        for chunk in new_tokens:
            tokens[chunk] = new_tokens.count(chunk)
        return tokens

    def indexed_chunks(
            self, chunks_objects: List[MinimalSource]) -> List[IndexedChunk]:

        index_chunks_objects: List[IndexedChunk] = []
        print()
        for chunk_object in tqdm(
            chunks_objects,
            desc="\x1b[1m\x1b[31mTokenizing\x1b[0m\x1b[0m",
            unit=" chunk"
        ):
            tokens = self.content_to_tokens_converter(chunk_object.content)
            index_object = IndexedChunk(
                source=chunk_object.__dict__,
                tokens=tokens, document_length=len(tokens)
            )
            index_chunks_objects.append(index_object)
        return index_chunks_objects
