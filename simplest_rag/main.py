import os
from typing import Iterable, List
import datetime as dt
import time

from annoy import AnnoyIndex
import cohere
from dotenv import load_dotenv, find_dotenv
import numpy as np

from simplest_rag.models.data_document import DataDocument


# create Search index
class RAG:
    NUM_TREES_ANNOY = 10
    NUM_NEIGHBORS_SEARCH = 10
    RERANK_MODEL = "rerank-english-v3.0"
    NUM_ANSWERS_RERANK = 5
    CHAT_MODEL = "command-a-03-2025"

    def __init__(self, data: Iterable[str]):
        load_dotenv(find_dotenv())
        self.cohere_client = cohere.Client(os.environ["COHERE_API_KEY"])
        self.data = data
        self.search_index = self.create_index()

    def create_index(self):
        embeds = np.array(self.cohere_client.embed(texts=list(self.data)).embeddings)

        search_index = AnnoyIndex(embeds.shape[1], "angular")
        for i in range(embeds.shape[0]):
            search_index.add_item(i, embeds[i])
        search_index.build(self.NUM_TREES_ANNOY)
        return search_index

    def get_embeddings(self, texts: np.ndarray[str] | List[str]):
        if isinstance(texts, np.ndarray):
            texts = texts.tolist()
        return np.array(self.cohere_client.embed(texts=texts).embeddings)

    def query_embeddings(self, queries: np.ndarray[str] | List[str]):
        # Get the query's embedding
        query_embeds = self.get_embeddings(queries)

        # Retrieve the nearest neighbors
        neighbors = []
        for query_embed in query_embeds:
            similar_item_ids = self.search_index.get_nns_by_vector(
                query_embed, self.NUM_NEIGHBORS_SEARCH, include_distances=True
            )
            responses = [self.data[i] for i in similar_item_ids[0]]
            scores = similar_item_ids[1]

            neighbors.append(
                {  # TODO: model for this
                    "texts": responses,
                    "distance": scores,
                }
            )
        return neighbors

    def rerank(self, query: str, responses: List[str], scores: List[float]):
        reranked_responses = self.cohere_client.rerank(
            model=self.RERANK_MODEL,
            query=query,
            documents=responses,
            top_n=self.NUM_ANSWERS_RERANK,
        )
        reranked_indexes = [r.index for r in reranked_responses.results]

        # Format the results
        return {  # TODO: model for this
            "previous_texts": responses,
            "previous_distance": scores,
            "texts": [responses[i] for i in reranked_indexes],
            "distance": [scores[i] for i in reranked_indexes],
        }

    def answer_from_rerank(self, question: str, rerank_result):
        results = "\n".join(rerank_result["texts"])

        prompt = f"""
            Excerpts from Interstellar's wikipedia page:
            {results}

            Question: {question}

            Note: Extract the answer from one of provided excerpts. If they do not answer the question, reply that you don't have enough information.
        """
        return self.cohere_client.chat(message=prompt, model=self.CHAT_MODEL).text

    def answer(self, questions: np.ndarray[str] | List[str]):
        questions = [questions] if isinstance(questions, str) else questions

        results = []
        for query, query_result in zip(questions, self.query_embeddings(questions)):
            rerank_result = self.rerank(
                query,
                query_result["texts"],
                query_result["distance"],
            )
            results.append(
                rerank_result
                | {
                    "answer": self.answer_from_rerank(query, rerank_result),
                }
            )
        return results


if __name__ == "__main__":
    document = DataDocument.from_json("data/interstellar.json")
    index = RAG(document.as_sentences())
    request_interval = dt.timedelta(seconds=5)

    questions = [
        "How much did Interstellar make?",
        "When did Interstellar production happen?",
        "Who is Interstellar's director?",
        "How well did the director knew the cast before filming?",
        "How many people watched Interstellar on its opening weekend in Brazil?",
    ]

    for question, answer in zip(questions, index.answer(questions)):
        print("=" * 40)
        print(f"Query: {question}")

        print("Similar responses:")
        for resp, score in zip(answer["previous_texts"], answer["previous_distance"]):
            print(f"- {resp} (score: {score})")
        print("=" * 40)

        print("Reranked responses:")
        for resp, score in zip(answer["texts"], answer["distance"]):
            print(f"- {resp} (score: {score})")
        print("=" * 40)

        print("Final answer:")
        print(answer["answer"])
        print("=" * 40)

        time.sleep(request_interval.total_seconds())
