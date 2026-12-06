# Health-worker assistant: week 1 starter

Answers community health workers' questions from trusted guidelines, citing the source of every answer.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export OPENAI_API_KEY="sk-..."     # Windows PowerShell: $env:OPENAI_API_KEY="sk-..."
```

Never commit your API key. Add `.venv/`, `index.json` and `vectors.npy` to `.gitignore`.

## Run

1. Put the guideline PDFs in a `docs/` folder and list each one's link in `docs/sources.md`.
2. `python ingest.py`: splits the PDFs into chunks and creates embeddings (costs a few cents).
3. `python ask.py "What are the danger signs after delivery?"`

## How it works

- **ingest.py** reads each PDF page, cuts the text into overlapping chunks of about 1,000 characters, and turns each chunk into an embedding: a list of numbers that captures its meaning.
- **ask.py** turns the question into an embedding, finds the 4 chunks with the most similar meaning, and asks the model to answer only from those chunks, citing them.
- If the question contains a danger sign, it shows a referral message first.