"""
Database connection setup — SQLAlchemy Core (no ORM).
Update the connection string below with your actual credentials.
"""

from sqlalchemy import create_engine, MetaData

# Format: postgresql://<user>:<password>@<host>:<port>/<database>
DATABASE_URL = "postgresql://postgres:123456@localhost:5432/training_db"

engine = create_engine(DATABASE_URL)
metadata = MetaData()