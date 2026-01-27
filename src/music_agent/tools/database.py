"""Database tools and configuration."""

import os
from pathlib import Path
from langchain_community.utilities import SQLDatabase

# Only include music-related tables, exclude health data tables
MUSIC_TABLES = ["spotify_listening_history", "tracks", "albums", "lyrics"]

# Cache for database URI (lazy initialization)
_DB_URI = None


def _get_database_uri() -> str:
    """Resolve database URI lazily when first needed.
    
    This ensures environment variables are loaded before path resolution.
    """
    global _DB_URI
    if _DB_URI is not None:
        return _DB_URI
    
    # Support both PostgreSQL (via DATABASE_URL) and SQLite (via MUSIC_DB_PATH or default)
    DATABASE_URL = os.getenv("DATABASE_URL")
    
    if DATABASE_URL:
        # PostgreSQL connection string provided
        _DB_URI = DATABASE_URL
        return _DB_URI
    
    # SQLite: resolve paths relative to project root (parent of src/)
    _project_root = Path(__file__).parent.parent.parent.parent
    
    _env_db_path = os.getenv("MUSIC_DB_PATH")
    if _env_db_path:
        DB_PATH = Path(_env_db_path)
    elif (_project_root / "data" / "music.db").exists():
        DB_PATH = _project_root / "data" / "music.db"
    else:
        DB_PATH = _project_root / "music.db"
    
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Music database not found at {DB_PATH}. "
            "Set DATABASE_URL (for PostgreSQL) or MUSIC_DB_PATH (for SQLite), "
            "or place music.db in project root or data/."
        )
    
    # SQLite URI with read-only mode for better concurrency
    # Read-only mode allows multiple concurrent connections without locking
    _DB_URI = f"sqlite:///{DB_PATH}?mode=ro"
    return _DB_URI


def get_sql_database() -> SQLDatabase:
    """Get SQL database connection with only music tables.
    
    Supports both PostgreSQL (via DATABASE_URL) and SQLite (via MUSIC_DB_PATH).
    """
    db_uri = _get_database_uri()
    try:
        # Try with include_tables parameter (if supported)
        return SQLDatabase.from_uri(
            db_uri,
            include_tables=MUSIC_TABLES,
            sample_rows_in_table_info=3
        )
    except TypeError:
        # Fallback if include_tables not supported
        return SQLDatabase.from_uri(
            db_uri,
            sample_rows_in_table_info=3
        )

