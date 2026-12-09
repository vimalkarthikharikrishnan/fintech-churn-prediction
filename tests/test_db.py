import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, text
from pandas.errors import DatabaseError  # pandas wraps the database's IntegrityError

from src import db


def tiny_clean(n=60, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "customer_id": [f"FS{100000 + i}" for i in range(n)],
        "age": rng.integers(18, 70, n),
        "region": rng.choice(["Metro", "Tier 1", "Tier 2", "Rural"], n),
        "employment_type": rng.choice(["Salaried", "Student", "Unknown"], n),
        "annual_income_inr": rng.uniform(12000, 190000, n).round(0),
        "account_tenure_months": rng.integers(1, 72, n),
        "app_plan": rng.choice(["Basic", "Plus", "Premium", "Unknown"], n),
        "risk_segment": rng.choice(["Low", "Medium", "High"], n),
        "monthly_transactions": rng.integers(0, 30, n),
        "monthly_spend_inr": rng.uniform(40, 2400, n).round(2),
        "average_balance_inr": rng.uniform(900, 28000, n).round(2),
        "failed_payments_6m": rng.integers(0, 6, n),
        "support_tickets_6m": rng.integers(0, 6, n),
        "days_since_last_login": rng.integers(0, 365, n),
        "has_savings_goal": rng.integers(0, 2, n),
        "auto_save_enabled": rng.integers(0, 2, n),
        "churn_90d": rng.integers(0, 2, n),
    })


@pytest.fixture
def setup(tmp_path):
    csv = tmp_path / "clean.csv"
    tiny_clean().to_csv(csv, index=False)
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    db.create_schema(engine)
    return engine, csv


def test_read_statements_names_and_splits():
    statements = db.read_statements(db.SQL_DIR / "queries.sql")
    assert len(statements) >= 5
    assert all(name and sql.lstrip().upper().startswith("SELECT") for name, sql in statements)
    assert not any(sql.rstrip().endswith(";") for _, sql in statements)


def test_load_and_verify_pass(setup):
    engine, csv = setup
    assert db.load_clean(engine, csv) == 60
    report = db.verify_against_csv(engine, csv)
    assert report["ok"].all()
    assert {"row count", "churned customers"} <= set(report["check"])


def test_verify_detects_a_changed_value(setup):
    engine, csv = setup
    db.load_clean(engine, csv)
    with engine.begin() as conn:
        conn.execute(text("UPDATE customers_clean SET churn_90d = 1 - churn_90d WHERE customer_id = 'FS100000'"))
    report = db.verify_against_csv(engine, csv)
    assert not report["ok"].all()
    assert not report.set_index("check").loc["churned customers", "ok"]


def test_verify_detects_a_missing_row(setup):
    engine, csv = setup
    db.load_clean(engine, csv)
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM customers_clean WHERE customer_id = 'FS100001'"))
    assert not db.verify_against_csv(engine, csv).set_index("check").loc["row count", "ok"]


def test_schema_can_be_rerun_and_resets_the_table(setup):
    engine, csv = setup
    db.load_clean(engine, csv)
    db.create_schema(engine)
    with engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM customers_clean")).scalar() == 0


def test_schema_rejects_duplicates_and_invalid_values(setup):
    engine, csv = setup
    db.load_clean(engine, csv)
    with pytest.raises(DatabaseError, match="UNIQUE|Duplicate"):
        db.load_clean(engine, csv)  # same customer ids again: primary key
    bad = tiny_clean(1, seed=5)
    bad.loc[0, ["customer_id", "churn_90d"]] = ["FS999999", 3]
    bad_csv = csv.parent / "bad.csv"
    bad.to_csv(bad_csv, index=False)
    with pytest.raises(DatabaseError, match="CHECK|constraint"):
        db.load_clean(engine, bad_csv)  # churn_90d must be 0 or 1
    with engine.connect() as conn:  # the failed loads left nothing behind
        assert conn.execute(text("SELECT COUNT(*) FROM customers_clean")).scalar() == 60


def test_check_and_query_files_run(setup):
    engine, csv = setup
    db.load_clean(engine, csv)
    for path in (db.SQL_DIR / "checks.sql", db.SQL_DIR / "queries.sql"):
        results = db.run_sql_file(engine, path)
        assert results and all(len(table) >= 1 for _, table in results)
    counts = dict(db.run_sql_file(engine, db.SQL_DIR / "checks.sql"))["row count and distinct customers"]
    assert counts.loc[0, "total_rows"] == 60 == counts.loc[0, "distinct_customers"]


def test_connection_url_needs_a_password(monkeypatch):
    monkeypatch.setattr(db, "load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("MYSQL_PASSWORD", raising=False)
    with pytest.raises(SystemExit):
        db.connection_url()
    monkeypatch.setenv("MYSQL_PASSWORD", "p@ss/word:1")
    url = db.connection_url()
    assert url.drivername == "mysql+pymysql" and url.host == "127.0.0.1"
    assert "p@ss/word:1" not in str(url)  # str() hides the password


def test_connection_url_picks_mysql_or_postgresql(monkeypatch):
    monkeypatch.setattr(db, "load_dotenv", lambda *a, **k: None)  # ignore any real .env
    monkeypatch.setenv("MYSQL_PASSWORD", "x")
    monkeypatch.setenv("POSTGRES_PASSWORD", "y")
    monkeypatch.delenv("DB_KIND", raising=False)
    assert db.connection_url().drivername == "mysql+pymysql" and db.connection_url().port == 3306
    monkeypatch.setenv("DB_KIND", "postgresql")
    monkeypatch.setenv("POSTGRES_SSLMODE", "require")
    url = db.connection_url()
    assert url.drivername == "postgresql+psycopg2" and url.port == 5432 and url.query == {"sslmode": "require"}
    monkeypatch.setenv("POSTGRES_PASSWORD", "")
    with pytest.raises(SystemExit):
        db.connection_url()
    monkeypatch.setenv("DB_KIND", "oracle")
    with pytest.raises(SystemExit):
        db.connection_url()
