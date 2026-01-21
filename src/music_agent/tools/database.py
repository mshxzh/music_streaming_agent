"""Database tools and configuration."""

import os
from pathlib import Path
from langchain_community.utilities import SQLDatabase

# Database configuration
# Resolve paths relative to project root (parent of src/)
_project_root = Path(__file__).parent.parent.parent.parent
DB_PATH = _project_root / "data" / "music.db"


if not Path(DB_PATH).exists():
    raise FileNotFoundError(
        f"Music database not found at {DB_PATH}. "
        "Set MUSIC_DB_PATH or place music.db in project root or data/."
    )

# Only include music-related tables, exclude health data tables
MUSIC_TABLES = ["spotify_listening_history", "tracks", "albums", "lyrics"]


def get_sql_database() -> SQLDatabase:
    """Get SQL database connection with only music tables."""
    try:
        # Try with include_tables parameter (if supported)
        return SQLDatabase.from_uri(
            f"sqlite:///{DB_PATH}",
            include_tables=MUSIC_TABLES,
            sample_rows_in_table_info=3
        )
    except TypeError:
        # Fallback if include_tables not supported
        return SQLDatabase.from_uri(
            f"sqlite:///{DB_PATH}",
            sample_rows_in_table_info=3
        )

