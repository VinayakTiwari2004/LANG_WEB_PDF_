from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
import numpy as np
from langchain_core.documents import Document
import re

class HybridRetriever:
    def __init__(self, collection, documents):
        self.collection = collection
        self.documents = documents or []
        if self.documents:
            corpus = [doc.page_content.split() for doc in self.documents]
            self.bm25 = BM25Okapi(corpus)
        else:
            self.bm25 = None
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def normalize_query(self, query: str) -> str:
        query = query.strip().lower()
        expansions = {
            "ai": "artificial intelligence",
            "ml": "machine learning",
            "covid": "coronavirus pandemic",
            "usa": "united states",
            "uk": "united kingdom"
        }
        for key, value in expansions.items():
            query = re.sub(r'\b' + key + r'\b', value, query)
        query = re.sub(r'[^\w\s]', '', query)
        return query

    def augment_query(self, query: str):
        query = self.normalize_query(query)
        # Additional expansions can be added based on error_log analysis
        extra_expansions = {
            "nasa": "national aeronautics and space administration",
            "ai": "artificial intelligence research"
        }
        for key, value in extra_expansions.items():
            if key in query:
                query += f" {value}"
        return query

    def retrieve(self, query: str, top_k: int = 5):
        candidates = []
        query = self.augment_query(query)

        try:
            dense_results = self.collection.query(query_texts=[query], n_results=top_k * 2)
            if dense_results and "documents" in dense_results:
                for doc, meta in zip(dense_results.get("documents", [[]])[0],
                                     dense_results.get("metadatas", [[]])[0]):
                    candidates.append(Document(page_content=doc, metadata=meta or {}))
        except Exception as e:
            print(f"[Dense retriever error] {e}")

        if self.bm25:
            bm25_scores = self.bm25.get_scores(query.split())
            top_indices = np.argsort(bm25_scores)[::-1][:top_k * 2]
            for idx in top_indices:
                if idx < len(self.documents):
                    candidates.append(self.documents[idx])

        unique = {}
        for doc in candidates:
            if doc.page_content not in unique:
                unique[doc.page_content] = doc
        candidates = list(unique.values())

        if candidates:
            pairs = [(query, doc.page_content) for doc in candidates]
            scores = self.reranker.predict(pairs)
            ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
            return [doc for doc, _ in ranked[:top_k]]

        return []
