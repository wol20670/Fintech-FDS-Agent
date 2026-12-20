"""Check that simulator recipients are valid on new and existing demo DBs."""
from app.models import database


def test_merchant_accounts_survive_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "simulation.db")
    database.init_db()
    database.seed_dummy_data()
    with database.get_db_connection() as conn:
        conn.execute("UPDATE accounts SET balance = 42 WHERE account_id = 'M2000000001'")
        conn.execute("DELETE FROM accounts WHERE account_id = 'M2000000002'")
    database.seed_dummy_data()
    with database.get_db_connection() as conn:
        rows = conn.execute(
            "SELECT account_id, balance FROM accounts WHERE account_type = 'M'"
        ).fetchall()
        assert dict(rows) == {"M2000000001": 42, "M2000000002": 30_000_000}
