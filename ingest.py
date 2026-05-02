import re, pickle
from typing import Dict, List
from tqdm import tqdm
# The vector database used to store and search through document embeddings
import chromadb
# The local LLM engine used for generating both embeddings and final responses
import ollama
from rank_bm25 import BM25Okapi

from config import *

def read_text_files(source_path: Path) -> Dict[str, str]:
    files = []
    if source_path.is_file() and source_path.suffix.lower() == ".txt":
        files = [source_path]
    else:
        files = list(source_path.rglob("*.txt"))
    out = {}
    for f in files:
        try:
            out[str(f)] = f.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            out[str(f)] = f.read_text(encoding="latin-1", errors="ignore")
    return out


def chunk_text(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    chunks = []
    i = 0
    while i < len(text):
        chunk = text[i:i + CHUNK_SIZE]
        chunks.append(chunk)
        i += CHUNK_SIZE - OVERLAP
    return chunks

def tokenize(text: str):
    return re.findall(r"[a-zA-Z0-9]+", text.lower())

def ingest(dir_path: str, embedding_model: str = EMBED_MODEL):
    # 1. Convert input path string to a Path object and read all .txt files
    src = Path(dir_path)
    docs = read_text_files(src)
    
    # 2. Check if any documents were found; if not, exit the program with an error
    if not docs:
        raise SystemExit(f"No .txt files found under: {src}")

    # 3. Initialize ChromaDB client (a vector database) and create/get a collection
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(COLLECTION_NAME)

    # 4. Prepare empty lists to store IDs, Metadata, Documents, and BM25 search tokens
    all_ids, all_metadatas, all_docs = [], [], []
    bm25_tokens, bm25_ids = [], []

    print(f"[ingest] Reading and chunking {len(docs)} file(s)...")
    
    # 5. Loop through each file, split text into smaller chunks, and store their info
    for file_path, text in docs.items():
        chunks = chunk_text(text)

        for idx, ch in enumerate(chunks):
            uid = f"{file_path}::chunk-{idx}" # Unique ID for each chunk
            all_ids.append(uid)
            all_docs.append(ch)
            all_metadatas.append({"source": file_path, "chunk": idx})
            bm25_tokens.append(tokenize(ch)) # Tokenizing for keyword-based search
            bm25_ids.append(uid)

    print(f"[ingest] Embedding {len(all_docs)} chunks with Ollama ({embedding_model})...")
    
    # 6. Convert each text chunk into a numerical vector (embedding) using the AI model
    embeddings = []
    for ch in tqdm(all_docs):
        e = ollama.embeddings(model=embedding_model, prompt=ch)
        embeddings.append(e["embedding"])

    print("[ingest] Upserting into Chroma...")
    
    # 7. Upload the data to the vector database in batches to avoid memory/limit issues
    BATCH = 256
    for i in range(0, len(all_ids), BATCH):
        collection.add(
            ids=all_ids[i:i+BATCH],
            embeddings=embeddings[i:i+BATCH],
            documents=all_docs[i:i+BATCH],
            metadatas=all_metadatas[i:i+BATCH],
        )

    print("[ingest] Writing BM25 corpus tokens...")
    
    # 8. Save the processed tokens to disk (Pickle files) for traditional keyword search
    with open(BM25_CORPUS_TOKENS_PKL, "wb") as f:
        pickle.dump(bm25_tokens, f)
    with open(BM25_IDS_PKL, "wb") as f:
        pickle.dump(bm25_ids, f)

    print("[ingest] Done.")