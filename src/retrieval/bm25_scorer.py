import json
from typing import Dict, List
class BM25Scorer:
    def query_tokenization(self, query: str) -> Dict:
        if not query:
            return {}
        all_chunks = query.split()
        tokens = {}
        for chunk in all_chunks:
            tokens[chunk] = all_chunks.count(chunk)
        return tokens

    def candidate_retrievals(self, inverted_index, query):

        candidate_retrieval = {}
        
        tokens = self.query_tokenization(query)
        for token in tokens:
            if token in inverted_index:
                for key, value in inverted_index[token].items():
                    if key in candidate_retrieval:
                        candidate_retrieval[key].update({token: value})
                    else:
                        candidate_retrieval[key] = {token: value}
        return candidate_retrieval
    def calculate_chunk_score(self, query: str, top_k: int):

        with open("data/processed/bm25_metadata.json", "r")as f:
            bm25_metadata = json.load(f)

        with open("data/processed/idf_scores.json", "r")as f:
            idf_scores = json.load(f)

        with open("data/processed/indexed_chunks.json", "r")as f:
            indexed_chunks = json.load(f)

        with open("data/processed/inverted_index.json", "r")as f:
            inverted_index = json.load(f)
        
        candidate_retrieval = self.candidate_retrievals(inverted_index, query)
        avdl = bm25_metadata["average_document_length"]
        scores = {}
        for index, token in candidate_retrieval.items():
            for k, tf in token.items():
                idf = idf_scores[k]
                dl = indexed_chunks[int(index)]['document_length']
                if index in scores:
                    s = scores[index]
                    s += idf * (tf * (1.5 + 1) / (tf + 1.5 * (1 - 0.75 + 0.75 * (dl / avdl))))
                    scores[index] = s
                else:
                    scores[index] = idf * (tf * (1.5 + 1) / (tf + 1.5 * (1 - 0.75 + 0.75 * (dl / avdl))))

        top_score = [item[0] for item in sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]]

        top_scores = []
        for index in top_score:
            top_scores.append(indexed_chunks[int(index)]["source"])
        return top_scores