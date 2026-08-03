"""
Semantic search using data stored in PostgreSQL (SQLAlchemy Core).
Loads embeddings from the database, converts them back to vectors,
and finds the top matches for a user query.
"""

import numpy as np
from sqlalchemy import select
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from db import engine
from models import destinations


def load_all_destinations():
    """Fetch all rows from the destinations table."""
    with engine.connect() as conn:
        result = conn.execute(select(destinations))
        rows = result.mappings().all()  # list of dict-like rows
    return rows


def bytes_to_vector(embedding_bytes):
    """Convert stored bytes back into a numpy float32 vector."""
    return np.frombuffer(embedding_bytes, dtype=np.float32)


def find_similar(user_input, rows, model, top_n=3):
    input_embedding = model.encode(user_input).reshape(1, -1)

    scores = []
    for row in rows:
        dest_embedding = bytes_to_vector(row["embedding"]).reshape(1, -1)
        score = cosine_similarity(input_embedding, dest_embedding)[0][0]
        scores.append((row, score))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_n]


def main():
    print("Loading model...")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    print("Loading destinations from database...")
    rows = load_all_destinations()
    print(f"Loaded {len(rows)} destinations from DB.")

    test_queries = [
        "modern city nightlife",
        "beach paradise",
        "mountain hiking",
        "romantic city with art",
    ]

    for query in test_queries:
        print(f"\nQuery: '{query}'")
        results = find_similar(query, rows, model)
        for row, score in results:
            print(f"  {row['name']} ({row['country']}) - score: {score:.3f}")


if __name__ == "__main__":
    main()