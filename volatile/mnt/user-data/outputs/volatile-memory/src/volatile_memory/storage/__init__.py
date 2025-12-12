"""
Storage backends for volatile-memory.

Supported backends:
- SQLite (default, zero dependencies): "sqlite:./memory.db" or "sqlite::memory:"
- PostgreSQL + pgvector (production): "postgresql://user:pass@host/db"

Usage:
    from volatile_memory.storage import create_storage
    
    # SQLite (for development/testing)
    storage = create_storage("sqlite:./memory.db")
    
    # PostgreSQL (for production)
    storage = create_storage("postgresql://user:pass@localhost/memories")
    
    # With custom embedding dimension
    storage = create_storage("sqlite:./memory.db", embedding_dim=768)
"""

from .base import StorageBackend, DecayConfig

__all__ = [
    "StorageBackend",
    "DecayConfig",
    "create_storage",
    "PostgresStorage",
    "SQLiteStorage",
]


def create_storage(
    connection_string: str,
    embedding_dim: int = 1536,
    auto_initialize: bool = True,
) -> StorageBackend:
    """
    Create a storage backend from a connection string.
    
    Connection string formats:
    - SQLite: "sqlite:./path/to/db.sqlite" or "sqlite::memory:"
    - PostgreSQL: "postgresql://user:password@host:port/database"
    
    Args:
        connection_string: Database connection string
        embedding_dim: Dimension of embedding vectors (must match your model)
        auto_initialize: Whether to create tables automatically
        
    Returns:
        Initialized storage backend
        
    Examples:
        # In-memory SQLite (great for testing)
        storage = create_storage("sqlite::memory:")
        
        # File-based SQLite
        storage = create_storage("sqlite:./memories.db")
        
        # PostgreSQL
        storage = create_storage(
            "postgresql://user:pass@localhost:5432/memories",
            embedding_dim=1536
        )
        
        # PostgreSQL with connection options
        storage = create_storage(
            "postgresql://user:pass@localhost/memories?sslmode=require"
        )
    """
    if connection_string.startswith("sqlite:"):
        return _create_sqlite(connection_string, embedding_dim, auto_initialize)
    
    elif connection_string.startswith(("postgresql://", "postgres://")):
        return _create_postgres(connection_string, embedding_dim, auto_initialize)
    
    else:
        raise ValueError(
            f"Unknown storage backend: {connection_string}\n"
            "Supported formats:\n"
            "  - sqlite:./path/to/db.sqlite\n"
            "  - sqlite::memory:\n"
            "  - postgresql://user:pass@host:port/database"
        )


def _create_sqlite(
    connection_string: str,
    embedding_dim: int,
    auto_initialize: bool,
) -> "SQLiteStorage":
    """Create SQLite storage from connection string"""
    from .sqlite import SQLiteStorage
    
    # Parse "sqlite:./path" or "sqlite::memory:"
    path = connection_string[7:]  # Remove "sqlite:"
    
    if path == ":memory:" or path == "memory:":
        db_path = ":memory:"
    else:
        db_path = path
    
    storage = SQLiteStorage(db_path, embedding_dim)
    if auto_initialize:
        storage.initialize()
    return storage


def _create_postgres(
    connection_string: str,
    embedding_dim: int,
    auto_initialize: bool,
) -> "PostgresStorage":
    """Create PostgreSQL storage from connection string"""
    try:
        from .postgres import PostgresStorage
    except ImportError as e:
        raise ImportError(
            "PostgreSQL backend requires additional dependencies.\n"
            "Install with: pip install psycopg2-binary pgvector"
        ) from e
    
    storage = PostgresStorage(connection_string, embedding_dim)
    if auto_initialize:
        storage.initialize()
    return storage


# Lazy imports for optional backends
def __getattr__(name):
    if name == "PostgresStorage":
        from .postgres import PostgresStorage
        return PostgresStorage
    elif name == "SQLiteStorage":
        from .sqlite import SQLiteStorage
        return SQLiteStorage
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
