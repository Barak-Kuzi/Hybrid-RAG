import pickle
# The local LLM engine used for generating both embeddings and final responses
import ollama
# The vector database used to store and search through document embeddings
import chromadb
from rank_bm25 import BM25Okapi
from typing  import List
import re

from config import *

class HybridRetriever:

    def __init__(self):
        # 1. Connect to the existing vector database (ChromaDB)
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = self.client.get_or_create_collection(COLLECTION_NAME)

        # 2. Load the pre-processed BM25 tokens (for keyword search) from disk
        with open(BM25_CORPUS_TOKENS_PKL, "rb") as f:
            tokens = pickle.load(f)

        # 3. Load the corresponding IDs for the BM25 chunks
        with open(BM25_IDS_PKL, "rb") as f:
            self.bm25_ids = pickle.load(f)

        # 4. Initialize the BM25 search engine with the loaded tokens
        self.bm25 = BM25Okapi(tokens)

    def vector_search(self, query):
        # Convert the user's question into a vector and search for similar chunks in ChromaDB
        emb = ollama.embeddings(model=EMBED_MODEL, prompt=query)["embedding"]
        res = self.collection.query(query_embeddings=[emb], n_results=TOP_K_VECTOR)
        return res["ids"][0]
    
    def tokenize(self, text):
        return re.findall(r"[a-zA-Z0-9]+", text.lower())

    def bm25_search(self, query):
        # Perform a classic keyword search (BM25) by scoring chunks against the query tokens
        tokens = self.tokenize(query)
        scores = self.bm25.get_scores(tokens)

        # Sort chunks by their score in descending order
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.bm25_ids[i] for i in ranked[:TOP_K_BM25]]

    def rrf_merge(self, list_a: List[str], list_b: List[str], k: int = 60, top_k: int = FINAL_TOP_K) -> List[str]:
        """Reciprocal Rank Fusion for two ranked lists of IDs."""
        # 1. Merge the two search results (Vector + BM25) into one optimized list using the RRF algorithm
        from collections import defaultdict
        scores = defaultdict(float)

        for lst in [list_a, list_b]:
            for rank, _id in enumerate(lst):
                # RRF Formula: Higher rank (smaller index) gives a higher score
                scores[_id] += 1.0 / (k + rank + 1)

        # 2. Sort the final combined list based on the new hybrid scores
        sorted_items = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)

        doc_ids = []
        for doc_id, score in sorted_items:
            doc_ids.append(doc_id)

        return doc_ids[:top_k]

    def retrieve(self, query):
        # 1. The main workflow: run both searches, merge them, and fetch the actual text content
        bm25_ids = self.bm25_search(query)
        vec_ids = self.vector_search(query)

        # 2. Combine results using RRF
        fused = self.rrf_merge(bm25_ids, vec_ids)

        # 3. Fetch the original text and metadata from the database using the final IDs
        data = self.collection.get(ids=fused)

        docs = data["documents"]
        metas = data["metadatas"]
        ids = data["ids"]

        # 4. Return a list of tuples containing (text_content, source_metadata)
        return list(zip(docs, metas, ids))