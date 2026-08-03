"""
Core recommendation logic: semantic search + fallback handling.
This ties together DB search with fallback logic for unclear/unknown queries.
"""

import random
import numpy as np
from sqlalchemy import select
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from db import engine
from models import destinations

# Below this similarity score, we don't trust the match
SIMILARITY_THRESHOLD = 0.35


def load_all_destinations():
    with engine.connect() as conn:
        result = conn.execute(select(destinations))
        return result.mappings().all()


def bytes_to_vector(embedding_bytes):
    return np.frombuffer(embedding_bytes, dtype=np.float32)


def semantic_search(user_input, rows, model, top_n=3):
    input_embedding = model.encode(user_input).reshape(1, -1)
    scores = []
    for row in rows:
        dest_embedding = bytes_to_vector(row["embedding"]).reshape(1, -1)
        score = cosine_similarity(input_embedding, dest_embedding)[0][0]
        scores.append((row, score))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_n]


def fallback_recommendations(rows, top_n=3):
    """Return random picks when no confident semantic match is found.
    Returns (row, score) tuples to match semantic_search()'s output shape,
    with score set to None since these aren't real similarity matches."""
    picks = random.sample(rows, min(top_n, len(rows)))
    return [(row, None) for row in picks]


def get_recommendations(user_input, rows, model, top_n=5):
    """
    Main entry point: returns (results, used_fallback: bool).
    Falls back if the query is empty/blank or the best match is too weak.
    """
    if not user_input or not user_input.strip():
        return fallback_recommendations(rows, top_n), True

    results = semantic_search(user_input, rows, model, top_n)
    best_score = results[0][1] if results else 0

    if best_score < SIMILARITY_THRESHOLD:
        return fallback_recommendations(rows, top_n), True

    return results, False


def main():
    print("Loading model...")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    print("Loading destinations from database...")
    rows = load_all_destinations()

    test_queries = [
        "romantic city with art",   # should be a confident semantic match
        "beach paradise",           # confident match
        "asdkjqwe123",               # gibberish -> fallback expected
        "",                          # empty -> fallback expected
    ]

    for query in test_queries:
        print(f"\nQuery: '{query}'")
        results, used_fallback = get_recommendations(query, rows, model)
        if used_fallback:
            print("  (No confident match — showing fallback suggestions)")
        for row, score in results:
            score_str = f"{score:.3f}" if score is not None else "N/A"
            print(f"  {row['name']} ({row['country']}) - score: {score_str}")


if __name__ == "__main__":
    main()