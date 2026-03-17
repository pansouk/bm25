# BM25 RAG Demo

A simple Retrieval-Augmented Generation (RAG) app that lets you ask questions about a text file. It uses BM25 and fake semantic search to find relevant chunks, then passes them to Claude as context to generate an answer.

---

## How it works

```
input.txt
    │
    ▼
chunk_text()       Split the full text into overlapping 180-word chunks
    │
    ▼
build_bm25()       Build a BM25 keyword search index over the chunks
fake_embeddings()  Generate random 256-dim vectors (placeholder for real embeddings)
    │
    ▼
  [user enters a query]
    │
    ├── bm25_search()       Score all chunks by keyword relevance, return top 3
    └── semantic_search()   Score all chunks by vector similarity, return top 3
    │
    ▼
  Top 2 BM25 + Top 2 Semantic chunks combined into context
    │
    ▼
claude_answer()    Send query + context to Claude, get a grounded answer
```

---

## Pipeline steps

### 1. Load (`load_input_file`)
Reads `input.txt` from the project directory. Raises a clear error if the file is missing.

### 2. Chunking (`chunk_text`)
Splits the text into chunks of 180 words each. Smaller chunks give BM25 more precise matches; 180 words is a reasonable default for most documents.

### 3. Tokenization (`tokenize`)
Cleans text before indexing or searching:
- Lowercases everything
- Removes punctuation and special characters
- Splits into a list of words

### 4. BM25 Index (`build_bm25`)
Tokenizes every chunk and feeds them into `BM25Okapi`. BM25 ranks chunks by how well they match a query, taking into account term frequency and document length.

### 5. Fake Embeddings (`fake_embeddings`)
Generates random vectors as a placeholder for real semantic embeddings. In a production app you would replace this with a real embedding model (e.g. `text-embedding-3-small`).

### 6. Search
- **`bm25_search`** — tokenizes the query, scores all chunks with BM25, returns top-k results with scores.
- **`semantic_search`** — computes dot-product similarity between a random query vector and the embedding matrix, returns top-k results.

### 7. Claude Answer (`claude_answer`)
Combines the top 2 BM25 and top 2 semantic chunks into a single context block, then calls Claude with a strict prompt: answer only from the provided context, or say "Not enough information."

---

## Setup

1. Add your text file as `input.txt` in the project folder.
2. Create a `.env` file:
```
ANTHROPIC_API_KEY=your_key_here
MODEL=claude-opus-4-6
```
3. Install dependencies:
```bash
pip install rank-bm25 numpy anthropic python-dotenv
```
4. Run:
```bash
python main.py
```

---

## Limitations

- Semantic search uses **random vectors**, so its results are meaningless. Replace `fake_embeddings` and `semantic_search` with a real embedding model for production use.
- No deduplication between BM25 and semantic results — the same chunk can appear twice in the context.
- Chunks have no overlap, so answers that span a chunk boundary may be missed.
