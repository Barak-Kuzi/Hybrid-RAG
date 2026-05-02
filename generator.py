# The local LLM engine used for generating both embeddings and final responses
import ollama

from config import *

def build_prompt(query, docs):
    context = "\n\n---\n\n".join(
        f"Source: {m['source']} [chunk {m['chunk']}]\n{d}"
        for d, m, _id in docs
    )

    return f"""
You are a precise assistant.

Answer ONLY from the context below.
If the answer is not there, say "I don't know".

Context:
{context}

Question:
{query}

Answer:
"""

def generate(query, docs):
    prompt = build_prompt(query, docs)

    res = ollama.generate(
        model=LLM_MODEL,
        prompt=prompt,
        stream=False,
        options={"temperature": 0.2}
    )

    return res["response"]