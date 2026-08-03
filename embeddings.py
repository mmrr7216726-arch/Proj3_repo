"""
Day 1: Generate embeddings for travel destinations and test semantic search.
No database yet — everything runs in memory.
"""

import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


def load_destinations(path="destinations.json"):
    with open(path, "r") as f:
        return json.load(f)


def generate_embeddings(destinations, model):
    """Adds an 'embedding' key to each destination dict."""
    for d in destinations:
        d["embedding"] = model.encode(d["description"])
    return destinations


def find_similar(user_input, destinations, model, top_n=3):
    """Returns the top_n most semantically similar destinations to user_input."""
    input_embedding = model.encode(user_input).reshape(1, -1)

    scores = []
    for d in destinations:
        dest_embedding = d["embedding"].reshape(1, -1)
        score = cosine_similarity(input_embedding, dest_embedding)[0][0]
        scores.append((d, score))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_n]


def main():
    print("Loading model...")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    print("Loading destinations...")
    destinations = load_destinations()
    print(f"Loaded {len(destinations)} destinations.")

    print("Generating embeddings...")
    destinations = generate_embeddings(destinations, model)
    print(f"Embedding shape: {destinations[0]['embedding'].shape}")

    # Test queries
    test_queries = [
        "romantic city with art",
        "beach paradise",
        "mountain hiking",
        "modern city nightlife",
    ]

    for query in test_queries:
        print(f"\nQuery: '{query}'")
        results = find_similar(query, destinations, model)
        for dest, score in results:
            print(f"  {dest['name']} ({dest['country']}) - score: {score:.3f}")


if __name__ == "__main__":
    main()