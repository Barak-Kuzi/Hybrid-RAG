# For easy, cross-platform filesystem path manipulation
from pathlib import Path

# ChromaDB storage location for vector embeddings
CHROMA_DIR = Path(".chroma")
# ChromaDB collection name
COLLECTION_NAME = "hybrid_rag"

BM25_DIR = Path("bm25_index")
BM25_DIR.mkdir(exist_ok=True)
BM25_CORPUS_TOKENS_PKL = BM25_DIR / "bm25_corpus_tokens.pkl"
BM25_IDS_PKL = BM25_DIR / "bm25_ids.pkl"

# Embedding model for generating vector representations of text chunks
EMBED_MODEL = "nomic-embed-text:latest"
# Language model for generation
LLM_MODEL = "llama3.1:latest"

CHUNK_SIZE = 800
OVERLAP = 150

TOP_K_VECTOR = 5
TOP_K_BM25 = 5
FINAL_TOP_K = 5