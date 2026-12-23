from typing import List

from src.models import MinimalSource
from src.retrieval.bm25_top_k import BM25Top_k


class ContextAugmenter:
    """Construct augmented prompts for Retrieval-Augmented Generation (RAG).

    Retrieves relevant source chunks using BM25 and combines them
    with the user's query to create a context-enriched prompt.
    Ensures that the generated prompt includes instructions for
    grounded, accurate, and context-based responses.
    """

    def build_augmented_prompt(
            self, query: str, top_k: List[MinimalSource]) -> str:

        """Build a context-enriched prompt from retrieved source chunks.

        Combines the user's query with the content of the retrieved
        sources and predefined instructions to create a structured prompt
        for context-grounded answer generation.

        Args:
            query: The user's original question.
            top_k: A list of retrieved MinimalSource objects containing
                the relevant context.

        Returns:
            A formatted prompt containing the instructions, retrieved
            context, and user's question.
        """

        context: List[str] = []
        for k in top_k:
            context.append(k.content)

        return (
            "You are an AI assistant operating within a"
            "Retrieval-Augmented Generation (RAG) system.\n"

            "Your task is to answer the user's "
            "question using the provided context.\n"

            "Instructions\n"

            "1. Use the provided context as your primary "
            "and only source of factual information.\n"
            "2. Answer the question accurately, clearly, and directly.\n"
            "3. Do not introduce information that is not supported "
            "by the provided context.\n"
            "4. If the context does not contain enough information to "
            "answer the question, explicitly state that you "
            "do not have enough information.\n"
            "5. If the context contains conflicting information, "
            "mention the conflict instead of guessing.\n"
            "6. Do not invent facts, explanations, names, "
            "dates, or references.\n"
            "7. Avoid unnecessary repetition and irrelevant details.\n"
            "8. Keep the answer concise while providing enough detail"
            " to address the question.\n"
            "9. Respond in the same language as the user's question.\n"

            "\nContext\n\n"
            f"{' '.join(context)}\n"

            "User Question\n"
            f"{query}\n"

            "Answer\n")

    def context_augmenter(self, query: str, k: int) -> str:

        """Retrieve relevant chunks and generate an augmented prompt.

        Uses BM25 retrieval to identify the top-k most relevant source
        chunks for the given query, then passes them to the prompt builder
        to generate a context-enriched prompt.

        Args:
            query: The user's question.
            k: The maximum number of source chunks to retrieve.

        Returns:
            A formatted prompt containing the retrieved context and query.
        """

        bm25_score = BM25Top_k()
        top_k = bm25_score.calculate_chunk_score(query, k)

        return self.build_augmented_prompt(query, top_k)
