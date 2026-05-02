# For parsing command-line arguments (e.g., --query "your question" or --reset)
import argparse
# For high-level file operations, like deleting the database folder during a reset
import shutil
# For easy, cross-platform filesystem path manipulation
from pathlib import Path
from ingest import ingest
from retriever import HybridRetriever
from generator import generate
from config import EMBED_MODEL, CHROMA_DIR

def chroma_reset():
    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
        print(f"Deleted existing ChromaDB directory at: {CHROMA_DIR}")
    else:
        print(f"No existing ChromaDB directory found at: {CHROMA_DIR}")

def main():
    parser = argparse.ArgumentParser(description="Hybrid RAG (BM25 + Chroma + Ollama)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest")
    p_ing.add_argument("--dir", required=True, help="Folder or .txt file")
    p_ing.add_argument("--embedding-model", default=EMBED_MODEL)

    p_ask = sub.add_parser("ask")
    p_ask.add_argument("--q", required=True)

    args = parser.parse_args()

    if args.cmd == "ingest":
        ingest(Path(args.dir), embedding_model=args.embedding_model)

    elif args.cmd == "ask":
        retriever = HybridRetriever()
        docs = retriever.retrieve(args.q)
        answer = generate(args.q, docs)

        print("\n=== Answer ===\n")
        print(answer)

    elif args.cmd == "reset":
        chroma_reset()

if __name__ == "__main__":
    main()
