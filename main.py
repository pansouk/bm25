import os
import re
import numpy as np
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv
import anthropic


load_dotenv()


# 1. AUTO-LOAD input.txt FROM SAME DIRECTORY
def load_input_file():
    file_path = os.path.join(os.path.dirname(__file__), "input.txt")

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            "input.txt not found. Please add it in the project folder."
        )

    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    print(f"Loaded 'input.txt' successfully ({len(text.split())} words)\n")
    return text


# 2. Chunking
def chunk_text(text, size=180):
    words = text.split()
    chunks = [" ".join(words[i : i + size]) for i in range(0, len(words), size)]
    print(f"Created {len(chunks)} chunks\n")
    return chunks


# 3.Tokenization fom BM25
def tokenize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()


# 4.BM25 Retreiver
def build_bm25(chunks):
    tokenized = [tokenize(c) for c in chunks]
    return BM25Okapi(tokenized)


def bm25_search(query, bm25, chunks, k=3):
    q = tokenize(query)
    scores = bm25.get_scores(q)
    idx = np.argsort(scores)[::-1][:k]
    return [{"chunk": chunks[i], "score": float(scores[i])} for i in idx]


# 5. Fake semantic search (placeholder embeddings)
def fake_embeddings(chunks):
    return np.random.rand(len(chunks), 256)


def semantic_search(query, chunks, embedding_matrix, k=3):
    q_vec = np.random.rand(256)
    scores = embedding_matrix @ q_vec
    idx = np.argsort(scores)[::-1][:k]
    return [{"chunk": chunks[i], "score": float(scores[i])} for i in idx]


# 6. CLAUDE Answer using context
def build_claude_client():
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("ANTHROPIC api key is missing")
    return anthropic.Anthropic(api_key=key)


def claude_answer(client, query, context):
    prompt = f"""
    You are a helpful assistant.
    Use ONLY the context below to answer the question.
    If the answer is not in the context, say: "Not enough information."

    Context:
    {context}

    Question: {query}

    Answer:
    """

    response = client.messages.create(
        model=os.getenv("MODEL", "claude-opus-4-6"),
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )

    try:
        return response.content[0].text
    except Exception:
        return str(response)


# 7. Main app
def main():
    print("\n=== RAG DEMO: input.txt -> Chunking -> BM25 -> Clause ===\n")
    # Load file
    full_text = load_input_file()
    # Chunking
    chunks = chunk_text(full_text)
    # BM25
    bm25 = build_bm25(chunks)
    # Embeddings
    embeddings = fake_embeddings(chunks)

    claude = build_claude_client()
    print("Claude loaded successfully.\n")

    while True:
        query = input("Enter your question (or press Enter to exit)").strip()
        if not query:
            print("Exiting...")
            break

        print("\nBM25 Results:")
        bm25_results = bm25_search(query, bm25, chunks)
        for r in bm25_results:
            print(f"    * Score {r['score']:.4f}\n  {r['chunk'][:200]}...")

        print("\nSemantic Results:")
        sem_results = semantic_search(query, chunks, embeddings)
        for r in sem_results:
            print(f"    * Score {r['score']:.4f}\n  {r['chunk'][:200]}...")

        # combined first 2 BM25 + 2 Semantic chunks
        context = "\n\n".join(
            [x["chunk"] for x in (bm25_results[:2] + sem_results[:2])]
        )

        print("\nClaude answer:")
        print(claude_answer(claude, query, context))
        print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    main()
