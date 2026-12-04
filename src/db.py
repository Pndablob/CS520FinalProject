"""
Database utilities for the GitSkills dataset.
Supports querying local SQLite database or connecting to Parquet mirrors.
"""

import os
import sqlite3
from typing import Dict, Optional
import pandas as pd

DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "agent_skills_sample.db",
)


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Returns a SQLite connection with row factory enabled."""
    path = db_path or DEFAULT_DB_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"Database file not found at: {path}")
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def get_table_counts(conn: Optional[sqlite3.Connection] = None) -> Dict[str, int]:
    """Returns the row count for all major tables."""
    close_on_exit = False
    if conn is None:
        conn = get_connection()
        close_on_exit = True

    try:
        cursor = conn.cursor()
        tables = [
            row[0]
            for row in cursor.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        ]
        counts = {}
        for table in tables:
            if not table.startswith("sqlite_"):
                cnt = cursor.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                counts[table] = cnt
        return counts
    finally:
        if close_on_exit:
            conn.close()


def load_representative_skills(
    conn: Optional[sqlite3.Connection] = None,
    limit: Optional[int] = None,
    only_valid_frontmatter: bool = True,
    min_body_chars: int = 50,
    include_repo_metadata: bool = False,
) -> pd.DataFrame:
    """
    Loads deduplicated representative skills (dedup_primary=1) containing full text.
    Optionally joins repository metadata (owner, stars, forks, created_at, language).
    """
    close_on_exit = False
    if conn is None:
        conn = get_connection()
        close_on_exit = True

    try:
        where_clauses = ["a.dedup_primary = 1", "a.content IS NOT NULL"]
        if only_valid_frontmatter:
            where_clauses.append("a.frontmatter_valid = 1")
        if min_body_chars > 0:
            where_clauses.append(f"a.body_chars >= {int(min_body_chars)}")

        where_str = " AND ".join(where_clauses)
        limit_str = f" LIMIT {int(limit)}" if limit else ""

        repo_cols = ""
        repo_join = ""
        if include_repo_metadata:
            repo_cols = """,
                r.owner AS repo_owner,
                r.stars AS repo_stars,
                r.forks AS repo_forks,
                r.is_fork AS repo_is_fork,
                r.language AS repo_language,
                r.created_at AS repo_created_at,
                r.pushed_at AS repo_pushed_at"""
            repo_join = "LEFT JOIN repos r ON a.repo_full_name = r.full_name"

        query = f"""
            SELECT
                a.repo_full_name,
                a.path,
                a.filename,
                a.file_sha,
                a.location_class,
                a.frontmatter_valid,
                a.name,
                a.description,
                a.body_chars,
                a.content,
                a.first_commit_at,
                a.last_commit_at,
                a.commit_count,
                a.first_commit_author,
                a.first_commit_author_type,
                a.last_commit_author,
                a.sibling_count,
                a.has_scripts,
                a.has_references{repo_cols}
            FROM artifacts a
            {repo_join}
            WHERE {where_str}
            ORDER BY a.file_sha
            {limit_str}
        """
        return pd.read_sql_query(query, conn)
    finally:
        if close_on_exit:
            conn.close()


def load_all_skill_occurrences(
    conn: Optional[sqlite3.Connection] = None,
    include_repo_metadata: bool = False,
) -> pd.DataFrame:
    """
    Loads all occurrences of skills across repositories to study clone distribution
    and (when include_repo_metadata=True) Type-1 genealogy across repositories.
    """
    close_on_exit = False
    if conn is None:
        conn = get_connection()
        close_on_exit = True

    try:
        if include_repo_metadata:
            query = """
                SELECT
                    a.repo_full_name,
                    a.path,
                    a.file_sha,
                    a.location_class,
                    a.dedup_primary,
                    a.frontmatter_valid,
                    a.name,
                    a.body_chars,
                    a.discovered_at,
                    a.first_commit_at,
                    a.last_commit_at,
                    a.commit_count,
                    a.first_commit_author,
                    a.first_commit_author_type,
                    a.sibling_count,
                    a.has_scripts,
                    a.has_references,
                    r.owner AS repo_owner,
                    r.stars AS repo_stars,
                    r.forks AS repo_forks,
                    r.is_fork AS repo_is_fork,
                    r.language AS repo_language,
                    r.created_at AS repo_created_at,
                    r.pushed_at AS repo_pushed_at
                FROM artifacts a
                LEFT JOIN repos r ON a.repo_full_name = r.full_name
            """
        else:
            query = """
                SELECT
                    repo_full_name,
                    path,
                    file_sha,
                    location_class,
                    dedup_primary,
                    discovered_at
                FROM artifacts
            """
        return pd.read_sql_query(query, conn)
    finally:
        if close_on_exit:
            conn.close()


def load_repos_metadata(conn: Optional[sqlite3.Connection] = None) -> pd.DataFrame:
    """Loads repository metadata."""
    close_on_exit = False
    if conn is None:
        conn = get_connection()
        close_on_exit = True

    try:
        query = (
            "SELECT full_name, owner, stars, forks, is_fork, language, "
            "license, created_at, pushed_at FROM repos"
        )
        return pd.read_sql_query(query, conn)
    finally:
        if close_on_exit:
            conn.close()
