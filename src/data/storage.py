"""
DuckDB storage layer for EquityLens.

Provides a thin wrapper around DuckDB for persisting and querying
DataFrames used throughout the analytics pipeline.
"""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import pandas as pd

logger = logging.getLogger(__name__)


class DuckDBStorage:
    """Manages a DuckDB database for EquityLens.

    Parameters
    ----------
    db_path:
        Path to the DuckDB database file.  Parent directories are created
        automatically.  Use ``":memory:"`` for an ephemeral in‐memory
        database (useful for tests).
    """

    def __init__(self, db_path: str = "data/equitylens.duckdb") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = duckdb.connect(database=db_path)
        logger.info("DuckDBStorage connected to %s", db_path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save_dataframe(
        self,
        df: pd.DataFrame,
        table_name: str,
        replace: bool = True,
    ) -> None:
        """Save a pandas DataFrame as a DuckDB table.

        Parameters
        ----------
        df:
            The DataFrame to persist.
        table_name:
            Target table name.
        replace:
            If *True* (default), drop the existing table first.
            If *False*, append to an existing table (schema must match).
        """
        if df.empty:
            logger.warning(
                "save_dataframe called with an empty DataFrame for table '%s' – skipping",
                table_name,
            )
            return

        if replace:
            self._conn.execute(f"DROP TABLE IF EXISTS {table_name}")
            self._conn.execute(
                f"CREATE TABLE {table_name} AS SELECT * FROM df"
            )
            logger.info(
                "Created table '%s' with %d rows", table_name, len(df)
            )
        else:
            if self.table_exists(table_name):
                self._conn.execute(
                    f"INSERT INTO {table_name} SELECT * FROM df"
                )
                logger.info(
                    "Appended %d rows to table '%s'", len(df), table_name
                )
            else:
                self._conn.execute(
                    f"CREATE TABLE {table_name} AS SELECT * FROM df"
                )
                logger.info(
                    "Created table '%s' with %d rows (append mode, table was new)",
                    table_name,
                    len(df),
                )

    def query(self, sql: str) -> pd.DataFrame:
        """Execute a SQL query and return the results as a DataFrame.

        Parameters
        ----------
        sql:
            Any valid DuckDB SQL statement.

        Returns
        -------
        pd.DataFrame
            Query result set.  Returns an empty DataFrame if the query
            produces no rows or is a DDL/DML statement.
        """
        try:
            result = self._conn.execute(sql)
            df = result.fetchdf()
            logger.debug("Query returned %d rows", len(df))
            return df
        except duckdb.Error:
            logger.error("DuckDB query failed", exc_info=True)
            raise

    def table_exists(self, table_name: str) -> bool:
        """Check whether *table_name* exists in the database."""
        result = self._conn.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?",
            [table_name],
        ).fetchone()
        return result is not None and result[0] > 0

    def get_table_info(self, table_name: str) -> pd.DataFrame:
        """Return column metadata for *table_name*.

        Returns a DataFrame with columns produced by ``PRAGMA table_info``:
        cid, name, type, notnull, dflt_value, pk.
        """
        if not self.table_exists(table_name):
            logger.warning("Table '%s' does not exist", table_name)
            return pd.DataFrame()
        return self._conn.execute(
            f"PRAGMA table_info('{table_name}')"
        ).fetchdf()

    def list_tables(self) -> list[str]:
        """Return a list of all user table names in the database."""
        df = self._conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'main'"
        ).fetchdf()
        return df["table_name"].tolist()

    # ------------------------------------------------------------------
    # Context manager / cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the underlying DuckDB connection."""
        self._conn.close()
        logger.info("DuckDBStorage connection closed")

    def __enter__(self) -> DuckDBStorage:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # noqa: ANN001
        self.close()

    def __repr__(self) -> str:
        return f"DuckDBStorage(db_path={self.db_path!r})"
