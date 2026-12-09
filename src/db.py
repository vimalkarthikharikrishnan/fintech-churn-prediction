"""MySQL storage for the cleaned data (Phase 7); PostgreSQL works too (set DB_KIND=postgresql).

    python -m src.db load      create the table and load data/processed/clean.csv
    python -m src.db check     run sql/checks.sql and compare the table with the CSV
    python -m src.db queries   run the sample queries in sql/queries.sql

Connection settings come from environment variables or the git-ignored `.env` file (see `.env.example`).
The password is never printed. Functions take an SQLAlchemy engine, so the tests run them on SQLite.
"""
import os
import sys

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, Engine

from src.config import CLEAN_CSV, ID_COL, ROOT, TARGET

SQL_DIR = ROOT / "sql"
TABLE = "customers_clean"
CHUNK_ROWS = 5000
MONEY_COLS = ["annual_income_inr", "monthly_spend_inr", "average_balance_inr"]


def connection_url() -> URL:
    """Build the database URL from .env / environment variables.

    DB_KIND=mysql (default, the course requirement) uses the MYSQL_* settings.
    DB_KIND=postgresql uses the POSTGRES_* settings (an optional second target, for example a local PostgreSQL or Neon).
    Raises a clear error if the password is missing.
    """
    load_dotenv(ROOT / ".env")
    kind = os.getenv("DB_KIND", "mysql").lower()
    if kind == "mysql":
        prefix, driver, default_port, default_user, default_db = "MYSQL", "mysql+pymysql", "3306", "churn_app", "fintech_churn"
    elif kind in {"postgres", "postgresql"}:
        prefix, driver, default_port, default_user, default_db = "POSTGRES", "postgresql+psycopg2", "5432", "churn_app", "fintech_churn"
    else:
        raise SystemExit("DB_KIND must be mysql or postgresql.")
    password = os.getenv(f"{prefix}_PASSWORD", "")
    if not password:
        raise SystemExit(f"{prefix}_PASSWORD is empty. Copy .env.example to .env and type your own password there.")
    query = {}
    if prefix == "POSTGRES" and os.getenv("POSTGRES_SSLMODE"):
        query["sslmode"] = os.environ["POSTGRES_SSLMODE"]  # for example `require` for a cloud database such as Neon
    return URL.create(
        driver,
        username=os.getenv(f"{prefix}_USER", default_user),
        password=password,
        host=os.getenv(f"{prefix}_HOST", "127.0.0.1"),
        port=int(os.getenv(f"{prefix}_PORT", default_port)),
        database=os.getenv(f"{prefix}_DATABASE", default_db),
        query=query,
    )


def get_engine() -> Engine:
    """Create the database connection (settings come from the .env file)."""
    return create_engine(connection_url(), pool_pre_ping=True)


def read_statements(path) -> list[tuple[str, str]]:
    """Split a .sql file into (name, statement) pairs. A `-- name: ...` comment names the next statement."""
    statements, name, lines = [], "", []
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if stripped.startswith("-- name:"):
            name = stripped[len("-- name:"):].strip()
        elif stripped.startswith("--") or not stripped:
            continue
        else:
            lines.append(line)
            if stripped.endswith(";"):
                statements.append((name, "\n".join(lines).rstrip(";")))
                name, lines = "", []
    return statements


def create_schema(engine: Engine, schema_path=SQL_DIR / "schema.sql") -> None:
    """Drop and recreate the table (see sql/schema.sql)."""
    with engine.begin() as conn:
        for _, statement in read_statements(schema_path):
            conn.execute(text(statement))


def load_clean(engine: Engine, csv_path=CLEAN_CSV) -> int:
    """Insert the cleaned CSV into an empty table in chunks. Returns the number of rows inserted."""
    df = pd.read_csv(csv_path)
    with engine.begin() as conn:  # one transaction: all rows or none
        df.to_sql(TABLE, conn, if_exists="append", index=False, chunksize=CHUNK_ROWS, method="multi")
    return len(df)


def run_sql_file(engine: Engine, path) -> list[tuple[str, pd.DataFrame]]:
    """Run every query in a .sql file and return (name, result) pairs."""
    with engine.connect() as conn:
        return [(name, pd.read_sql(text(sql), conn)) for name, sql in read_statements(path)]


def verify_against_csv(engine: Engine, csv_path=CLEAN_CSV) -> pd.DataFrame:
    """Compare the table with the CSV: row count, unique ids, churners and column sums. Returns a pass/fail table."""
    csv = pd.read_csv(csv_path)
    db = pd.read_sql(text(f"SELECT * FROM {TABLE}"), engine)
    checks = [
        ("row count", len(csv), len(db)),
        ("distinct customer ids", csv[ID_COL].nunique(), db[ID_COL].nunique()),
        ("churned customers", int(csv[TARGET].sum()), int(db[TARGET].sum())),
        ("same customer ids", True, set(csv[ID_COL]) == set(db[ID_COL])),
    ]
    merged = csv.merge(db, on=ID_COL, suffixes=("_csv", "_db"))
    for col in [c for c in csv.columns if c != ID_COL]:
        if col in MONEY_COLS:
            same = np.allclose(merged[f"{col}_csv"].astype(float), merged[f"{col}_db"].astype(float), atol=0.005)
        elif csv[col].dtype.kind in "if":
            same = (merged[f"{col}_csv"].to_numpy() == merged[f"{col}_db"].to_numpy()).all()
        else:
            same = (merged[f"{col}_csv"] == merged[f"{col}_db"]).all()
        checks.append((f"{col}: every value equal", True, bool(same)))
    out = pd.DataFrame(checks, columns=["check", "csv", "database"])
    out["ok"] = out["csv"] == out["database"]
    return out


def main(argv=None) -> int:
    """Run one command: load, check or queries."""
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1 or args[0] not in {"load", "check", "queries"}:
        print(__doc__)
        return 2
    engine = get_engine()
    pd.set_option("display.width", 160)
    if args[0] == "load":
        create_schema(engine)
        rows = load_clean(engine)
        print(f"loaded {rows:,} rows into {TABLE}")
        print(verify_against_csv(engine).to_string(index=False))
    elif args[0] == "check":
        for name, result in run_sql_file(engine, SQL_DIR / "checks.sql"):
            print(f"\n{name}\n{result.to_string(index=False)}")
        report = verify_against_csv(engine)
        print("\ntable against data/processed/clean.csv\n" + report.to_string(index=False))
        if not report["ok"].all():
            print("\nFAILED: the table does not match the CSV")
            return 1
        print("\nall checks passed")
    else:
        for name, result in run_sql_file(engine, SQL_DIR / "queries.sql"):
            print(f"\n{name}\n{result.to_string(index=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
