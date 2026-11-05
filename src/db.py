"""
Database utilities for the GitSkills dataset.
Supports querying local SQLite database or connecting to Parquet mirrors.
"""

import os
import sqlite3
from typing import Optional, List, Dict, Any
import pandas as pd

DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "agent_skills_sample.db")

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
        tables = [row[0] for row in cursor.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()]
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
    min_body_chars: int = 50
) -> pd.DataFrame:
    """
    Loads deduplicated representative skills (dedup_primary=1) containing full text.
    """
    close_on_exit = False
    if conn is None:
        conn = get_connection()
        close_on_exit = True

    try:
        where_clauses = ["dedup_primary = 1", "content IS NOT NULL"]
        if only_valid_frontmatter:
            where_clauses.append("frontmatter_valid = 1")
        if min_body_chars > 0:
            where_clauses.append(f"body_chars >= {min_body_chars}")
            
        where_str = " AND ".join(where_clauses)
        limit_str = f" LIMIT {limit}" if limit else ""
        
        query = f"""
            SELECT 
                repo_full_name,
                path,
                filename,
                file_sha,
                location_class,
                frontmatter_valid,
                name,
                description,
                body_chars,
                content,
                first_commit_at,
                last_commit_at,
                commit_count,
                first_commit_author,
                last_commit_author
            FROM artifacts
            WHERE {where_str}
            ORDER BY file_sha
            {limit_str}
        """
        df = pd.read_sql_query(query, conn)
        return df
    finally:
        if close_on_exit:
            conn.close()

def load_all_skill_occurrences(conn: Optional[sqlite3.Connection] = None) -> pd.DataFrame:
    """
    Loads all occurrences of skills across repositories to study clone distribution.
    """
    close_on_exit = False
    if conn is None:
        conn = get_connection()
        close_on_exit = True

    try:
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
        df = pd.read_sql_query(query, conn)
        return df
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
        query = "SELECT full_name, owner, stars, forks, is_fork, language, license, created_at, pushed_at FROM repos"
        df = pd.read_sql_query(query, conn)
        return df
    finally:
        if close_on_exit:
            conn.close()

