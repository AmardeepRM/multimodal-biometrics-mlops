"""Initialize PostgreSQL database schema.

Usage:
    python scripts/init_db.py

Reads DATABASE_URL from environment or defaults to:
    postgresql://biometrics:biometrics@localhost:5432/biometrics
"""

import logging
import sys

sys.path.append(".")
from src.multimodal_biometrics.db.client import PipelineDB

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> None:
    db = PipelineDB()
    db.init_schema()
    print("Database schema initialized successfully.")

    # Verify tables exist
    import psycopg2
    conn = psycopg2.connect(db.dsn)
    with conn.cursor() as cur:
        cur.execute("""
            SELECT table_name FROM information_schema.tables
            WHERE table_schema = 'public' AND table_type = 'BASE TABLE'
            ORDER BY table_name
        """)
        tables = [row[0] for row in cur.fetchall()]
    conn.close()

    print(f"\nTables created: {len(tables)}")
    for t in tables:
        print(f"  - {t}")

    db.close()


if __name__ == "__main__":
    main()
