"""Step 2: answer a question using only the guideline chunks.

Run:  python ask.py "What are the danger signs after delivery?"
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from openai import OpenAI

EMBED_MODEL = "text-embedding-3-small"
# Pick a small, low-cost chat model from https://platform.openai.com/docs/models
CHAT_MODEL = os.environ.get("CHAT_MODEL", "gpt-4o-mini")
TOP_K = 4  # how many chunks to give the model

# First version of the emergency check. You will improve this in later weeks.
DANGER_WORDS = [
    "heavy bleeding", "convulsion", "fits", "unconscious", "not breathing",
    "severe headache", "blurred vision", "high fever", "baby not feeding",
]

SYSTEM_PROMPT = """You help community health workers in Nigeria.
Answer ONLY from the numbered passages provided.
If the passages do not answer the question, reply exactly: "I don't know. The guidelines I have don't cover this."
Keep answers short and practical. After each fact, cite the passage number like [1].
You are a reference tool, not a diagnosis."""

client = OpenAI()
records = json.loads(Path("index.json").read_text())
vectors = np.load("vectors.npy")


def search(question: str):
    """Return the TOP_K chunks most similar to the question (cosine similarity)."""
    q = client.embeddings.create(model=EMBED_MODEL, input=[question]).data[0].embedding
    q = np.array(q, dtype=np.float32)
    scores = vectors @ q / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(q))
    best = np.argsort(scores)[::-1][:TOP_K]
    return [(records[i], float(scores[i])) for i in best]


def answer(question: str):
    if any(word in question.lower() for word in DANGER_WORDS):
        print("DANGER SIGN: refer the patient to the nearest health facility now.\n")

    hits = search(question)
    passages = "\n\n".join(f"[{n}] {r['text']}" for n, (r, _) in enumerate(hits, start=1))
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Passages:\n{passages}\n\nQuestion: {question}"},
        ],
    )
    print(resp.choices[0].message.content, "\n\nSources:")
    for n, (r, score) in enumerate(hits, start=1):
        print(f"  [{n}] {r['source']}, page {r['page']} (similarity {score:.2f})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python ask.py "your question"')
    answer(sys.argv[1])