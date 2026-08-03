"""
Table definition — SQLAlchemy Core (no ORM).
"""

from sqlalchemy import Table, Column, Integer, String, LargeBinary
from db import metadata

destinations = Table(
    "destinations",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("name", String),
    Column("country", String),
    Column("description", String),
    Column("category", String),
    Column("embedding", LargeBinary),  # store embedding as bytes
)