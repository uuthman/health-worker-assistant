"""Step 1: turn the guideline PDFs in docs/ into searchable chunks.

Run:  python ingest.py
Output: index.json (the chunks and where they came from) and vectors.npy (their embeddings).
"""
import json
from pathlib import Path

import numpy as np
from openai import OpenAI
from pypdf import PdfReader

DOCS_DIR = Path("docs")
EMBED_MODEL = "text-embedding-3-small"
CHUNK_CHARS = 1000   # roughly 150-200 words per chunk
OVERLAP_CHARS = 200  # overlap so a sentence cut at a boundary still appears whole once

client = OpenAI()  # reads OPENAI_API_KEY from your environment


def chunk_text(text: str):
    """Split text into overlapping pieces of about CHUNK_CHARS characters."""
    text = " ".join(text.split())  # collapse whitespace and line breaks
    chunks, start = [], 0
    while start < len(text):
        end = min(start + CHUNK_CHARS, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - OVERLAP_CHARS
    return chunks


def main():
    records = []
    for pdf in sorted(DOCS_DIR.glob("*.pdf")):
        reader = PdfReader(pdf)
        for page_no, page in enumerate(reader.pages, start=1):
            for chunk in chunk_text(page.extract_text() or ""):
                if len(chunk) > 100:  # skip near-empty bits such as page headers
                    records.append({"source": pdf.name, "page": page_no, "text": chunk})

    if not records:
        raise SystemExit("No text found. Put your guideline PDFs in the docs/ folder.")

    print(f"Embedding {len(records)} chunks...")
    vectors = []
    for i in range(0, len(records), 100):  # send in batches of 100
        batch = [r["text"] for r in records[i:i + 100]]
        resp = client.embeddings.create(model=EMBED_MODEL, input=batch)
        vectors.extend(d.embedding for d in resp.data)

    np.save("vectors.npy", np.array(vectors, dtype=np.float32))
    Path("index.json").write_text(json.dumps(records, indent=1))
    print("Done: index.json and vectors.npy written.")


if __name__ == "__main__":
    main()