import sqlite3
from pathlib import Path
from typing import Any

from payguard.schemas import PolicyDocument, RiskCategory, TransactionRecord


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS transactions (
    tx_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    merchant_id TEXT NOT NULL,
    card_id TEXT NOT NULL,
    device_id TEXT NOT NULL,
    ip_address TEXT NOT NULL,
    amount REAL NOT NULL,
    currency TEXT NOT NULL,
    merchant_category TEXT NOT NULL,
    region TEXT NOT NULL,
    timestamp_epoch INTEGER NOT NULL,
    dispute_text TEXT NOT NULL,
    is_fraud INTEGER NOT NULL,
    fraud_pattern TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tx_user_ts ON transactions(user_id, timestamp_epoch);
CREATE INDEX IF NOT EXISTS idx_tx_device_ts ON transactions(device_id, timestamp_epoch);
CREATE INDEX IF NOT EXISTS idx_tx_merchant ON transactions(merchant_id);

CREATE TABLE IF NOT EXISTS policies (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    category TEXT NOT NULL,
    body TEXT NOT NULL
);
"""


class TransactionStore:
    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_SQL)

    def close(self) -> None:
        self.conn.close()

    def load_transactions(self, records: list[TransactionRecord]) -> None:
        rows = [
            (
                r.tx_id,
                r.user_id,
                r.merchant_id,
                r.card_id,
                r.device_id,
                r.ip_address,
                r.amount,
                r.currency,
                r.merchant_category,
                r.region,
                r.timestamp_epoch,
                r.dispute_text,
                r.is_fraud,
                r.fraud_pattern.value,
            )
            for r in records
        ]
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO transactions (
                tx_id, user_id, merchant_id, card_id, device_id, ip_address,
                amount, currency, merchant_category, region, timestamp_epoch,
                dispute_text, is_fraud, fraud_pattern
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.conn.commit()

    def load_policies(self, policies: list[PolicyDocument]) -> None:
        rows = [(p.doc_id, p.title, p.category, p.body) for p in policies]
        self.conn.executemany(
            "INSERT OR REPLACE INTO policies (doc_id, title, category, body) VALUES (?, ?, ?, ?)",
            rows,
        )
        self.conn.commit()

    def get_transaction(self, tx_id: str) -> TransactionRecord | None:
        row = self.conn.execute("SELECT * FROM transactions WHERE tx_id = ?", (tx_id,)).fetchone()
        if row is None:
            return None
        return self._row_to_transaction(row)

    def list_transactions(self, limit: int | None = None) -> list[TransactionRecord]:
        sql = "SELECT * FROM transactions ORDER BY timestamp_epoch ASC"
        params: tuple[Any, ...] = ()
        if limit is not None:
            sql += " LIMIT ?"
            params = (limit,)
        rows = self.conn.execute(sql, params).fetchall()
        return [self._row_to_transaction(r) for r in rows]

    def list_policies(self) -> list[PolicyDocument]:
        rows = self.conn.execute("SELECT * FROM policies ORDER BY doc_id ASC").fetchall()
        return [
            PolicyDocument(
                doc_id=r["doc_id"],
                title=r["title"],
                category=r["category"],
                body=r["body"],
            )
            for r in rows
        ]

    def query_risk_features(self, tx_id: str) -> dict[str, Any]:
        tx = self.get_transaction(tx_id)
        if tx is None:
            raise KeyError(f"Transaction {tx_id!r} not found")

        one_hour_ago = tx.timestamp_epoch - 3600
        one_day_ago = tx.timestamp_epoch - 86400

        # Strictly filter timestamp_epoch < tx.timestamp_epoch to prevent future data leakage.
        user_stats = self.conn.execute(
            """
            SELECT
                COUNT(*) AS user_total_tx,
                COALESCE(AVG(amount), 0.0) AS user_avg_amount,
                SUM(CASE WHEN timestamp_epoch >= ? AND timestamp_epoch < ? THEN 1 ELSE 0 END) AS user_1h_count,
                SUM(CASE WHEN timestamp_epoch >= ? AND timestamp_epoch < ? THEN 1 ELSE 0 END) AS user_24h_count,
                SUM(CASE WHEN timestamp_epoch < ? AND is_fraud = 1 THEN 1 ELSE 0 END) AS user_prior_fraud
            FROM transactions
            WHERE user_id = ? AND timestamp_epoch < ?
            """,
            (
                one_hour_ago,
                tx.timestamp_epoch,
                one_day_ago,
                tx.timestamp_epoch,
                tx.timestamp_epoch,
                tx.user_id,
                tx.timestamp_epoch,
            ),
        ).fetchone()

        device_stats = self.conn.execute(
            """
            SELECT
                COUNT(DISTINCT user_id) AS device_distinct_users,
                COUNT(DISTINCT card_id) AS device_distinct_cards,
                SUM(CASE WHEN timestamp_epoch >= ? AND timestamp_epoch < ? THEN 1 ELSE 0 END) AS device_1h_count
            FROM transactions
            WHERE device_id = ? AND timestamp_epoch < ?
            """,
            (one_hour_ago, tx.timestamp_epoch, tx.device_id, tx.timestamp_epoch),
        ).fetchone()

        merchant_stats = self.conn.execute(
            """
            SELECT
                COUNT(*) AS merchant_tx_count,
                COALESCE(AVG(amount), 0.0) AS merchant_avg_amount,
                SUM(CASE WHEN dispute_text != '' THEN 1 ELSE 0 END) AS merchant_dispute_count
            FROM transactions
            WHERE merchant_id = ? AND timestamp_epoch < ?
            """,
            (tx.merchant_id, tx.timestamp_epoch),
        ).fetchone()

        user_avg = float(user_stats["user_avg_amount"] or 1.0)
        merchant_count = max(int(merchant_stats["merchant_tx_count"] or 0), 1)

        return {
            "tx_id": tx.tx_id,
            "amount": tx.amount,
            "amount_to_user_avg_ratio": round(tx.amount / max(user_avg, 1.0), 3),
            "user_1h_count": int(user_stats["user_1h_count"] or 0),
            "user_24h_count": int(user_stats["user_24h_count"] or 0),
            "user_prior_fraud": int(user_stats["user_prior_fraud"] or 0),
            "device_distinct_users": int(device_stats["device_distinct_users"] or 0),
            "device_distinct_cards": int(device_stats["device_distinct_cards"] or 0),
            "device_1h_count": int(device_stats["device_1h_count"] or 0),
            "merchant_avg_amount": round(float(merchant_stats["merchant_avg_amount"] or 0.0), 2),
            "merchant_dispute_rate": round(int(merchant_stats["merchant_dispute_count"] or 0) / merchant_count, 4),
        }

    @staticmethod
    def _row_to_transaction(row: sqlite3.Row) -> TransactionRecord:
        return TransactionRecord(
            tx_id=row["tx_id"],
            user_id=row["user_id"],
            merchant_id=row["merchant_id"],
            card_id=row["card_id"],
            device_id=row["device_id"],
            ip_address=row["ip_address"],
            amount=float(row["amount"]),
            currency=row["currency"],
            merchant_category=row["merchant_category"],
            region=row["region"],
            timestamp_epoch=int(row["timestamp_epoch"]),
            dispute_text=row["dispute_text"],
            is_fraud=int(row["is_fraud"]),
            fraud_pattern=RiskCategory(row["fraud_pattern"]),
        )
