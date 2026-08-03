"""
Load destinations.json, generate embeddings, and insert into PostgreSQL
using SQLAlchemy Core.
"""

import json
import numpy as np
from sentence_transformers import SentenceTransformer
from db import engine
from models import destinations


def load_destinations(path="destinations.json"):
    with open(path, "r") as f:
        return json.load(f)


def main():
    print("Loading model...")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    print("Loading destinations.json...")
    data = load_destinations()
    print(f"Loaded {len(data)} destinations.")

    print("Generating embeddings and preparing rows...")
    rows = []
    for d in data:
        embedding = model.encode(d["description"])
        embedding_bytes = embedding.astype(np.float32).tobytes()  # numpy array -> bytes
        rows.append({
            "name": d["name"],
            "country": d["country"],
            "description": d["description"],
            "category": d["category"],
            "embedding": embedding_bytes,
        })

    print("Inserting into database...")
    with engine.connect() as conn:
        conn.execute(destinations.insert(), rows)
        conn.commit()

    print(f"Inserted {len(rows)} destinations into the database.")


if __name__ == "__main__":
    main()