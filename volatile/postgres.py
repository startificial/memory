"""
PostgreSQL + pgvector storage backend.

This is the recommended production backend for volatile-memory.
It handles vectors, structured data, and associations in a single system.

Requirements:
    pip install psycopg2-binary pgvector

Setup:
    1. Create a PostgreSQL database
    2. Enable pgvector: CREATE EXTENSION vector;
    3. Use PostgresStorage.initialize() to create tables

Connection string format:
    postgresql://user:password@host:port/database
"""

import json
import math
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Iterator
from uuid import UUID

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor, execute_values
    from pgvector.psycopg2 import register_vector
except ImportError:
    raise ImportError(
        "PostgreSQL backend requires psycopg2 and pgvector. "
        "Install with: pip install psycopg2-binary pgvector"
    )

from .base import StorageBackend, DecayConfig
from ..core.types import (
    MemoryUnit,
    MemoryContent,
    EmotionalGist,
    Association,
    AssociationType,
    ConsolidationLevel,
    Granularity,
    RecallEvent,
)


# SQL for table creation
SCHEMA_SQL = """
-- Enable pgvector extension (run as superuser if needed)
CREATE EXTENSION IF NOT EXISTS vector;

-- Main memories table
CREATE TABLE IF NOT EXISTS memories (
    id UUID PRIMARY KEY,
    granularity VARCHAR(50) NOT NULL,
    
    -- Content fields
    raw_text TEXT,
    summary TEXT,
    emotional_gist JSONB NOT NULL,
    
    -- Embeddings (dimension configurable)
    embedding vector({embedding_dim}),
    gist_embedding vector({embedding_dim}),
    
    -- Hierarchy
    parent_id UUID REFERENCES memories(id) ON DELETE SET NULL,
    children_ids UUID[] DEFAULT ARRAY[]::UUID[],
    
    -- Temporal
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    last_recalled TIMESTAMP WITH TIME ZONE,
    
    -- Consolidation
    is_consolidated BOOLEAN NOT NULL DEFAULT FALSE,
    consolidation_level VARCHAR(50) NOT NULL DEFAULT 'full',
    
    -- Strength and recall
    strength FLOAT NOT NULL DEFAULT 1.0,
    recall_count INTEGER NOT NULL DEFAULT 0,
    recall_history JSONB DEFAULT '[]'::JSONB,
    
    -- Flexible metadata
    metadata JSONB DEFAULT '{}'::JSONB
);

-- Associations table
CREATE TABLE IF NOT EXISTS associations (
    id UUID PRIMARY KEY,
    source_id UUID NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    target_id UUID NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    association_type VARCHAR(50) NOT NULL,
    strength FLOAT NOT NULL DEFAULT 1.0,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    last_activated TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    activation_count INTEGER NOT NULL DEFAULT 1,
    metadata JSONB DEFAULT '{}'::JSONB,
    
    -- Prevent duplicate associations
    UNIQUE(source_id, target_id, association_type)
);

-- Indexes for common queries
CREATE INDEX IF NOT EXISTS idx_memories_consolidated ON memories(is_consolidated);
CREATE INDEX IF NOT EXISTS idx_memories_strength ON memories(strength);
CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_memories_last_recalled ON memories(last_recalled DESC NULLS LAST);

CREATE INDEX IF NOT EXISTS idx_associations_source ON associations(source_id);
CREATE INDEX IF NOT EXISTS idx_associations_target ON associations(target_id);
CREATE INDEX IF NOT EXISTS idx_associations_strength ON associations(strength);
CREATE INDEX IF NOT EXISTS idx_associations_type ON associations(association_type);

-- Vector indexes (IVFFlat for larger datasets, HNSW for smaller/faster)
-- Using HNSW as default - better for dynamic datasets
CREATE INDEX IF NOT EXISTS idx_memories_embedding ON memories 
    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX IF NOT EXISTS idx_memories_gist_embedding ON memories 
    USING hnsw (gist_embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);

-- GIN index for JSONB queries
CREATE INDEX IF NOT EXISTS idx_memories_metadata ON memories USING GIN (metadata);
CREATE INDEX IF NOT EXISTS idx_memories_gist_tags ON memories USING GIN ((emotional_gist->'salience_tags'));
"""


class PostgresStorage(StorageBackend):
    """
    PostgreSQL + pgvector storage backend.
    
    This backend stores everything in PostgreSQL:
    - Memories with vector embeddings (pgvector)
    - Associations as a separate table with foreign keys
    - All metadata as JSONB for flexibility
    
    Usage:
        storage = PostgresStorage(
            connection_string="postgresql://user:pass@localhost/memories",
            embedding_dim=1536  # Match your embedding model
        )
        storage.initialize()
        
        # Use storage...
        
        storage.close()
    
    Or with context manager:
        with PostgresStorage(...) as storage:
            storage.initialize()
            # Use storage...
    """
    
    def __init__(
        self,
        connection_string: str,
        embedding_dim: int = 1536,
        pool_size: int = 5,
    ):
        """
        Initialize PostgreSQL storage.
        
        Args:
            connection_string: PostgreSQL connection string
            embedding_dim: Dimension of embedding vectors (must match your model)
            pool_size: Connection pool size (not implemented in basic version)
        """
        self.connection_string = connection_string
        self.embedding_dim = embedding_dim
        self._conn = None
    
    @property
    def conn(self):
        """Get or create connection"""
        if self._conn is None or self._conn.closed:
            self._conn = psycopg2.connect(self.connection_string)
            register_vector(self._conn)
        return self._conn
    
    @contextmanager
    def cursor(self, commit: bool = True):
        """Context manager for cursor with auto-commit"""
        cur = self.conn.cursor(cursor_factory=RealDictCursor)
        try:
            yield cur
            if commit:
                self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        finally:
            cur.close()
    
    def initialize(self) -> None:
        """Create tables and indexes"""
        schema = SCHEMA_SQL.format(embedding_dim=self.embedding_dim)
        with self.cursor() as cur:
            cur.execute(schema)
    
    def close(self) -> None:
        """Close database connection"""
        if self._conn and not self._conn.closed:
            self._conn.close()
    
    # ==================== Memory Operations ====================
    
    def save(self, memory: MemoryUnit) -> None:
        """Save memory to long-term storage"""
        memory.is_consolidated = True
        self._upsert_memory(memory)
    
    def save_working(self, memory: MemoryUnit) -> None:
        """Save memory to working memory"""
        memory.is_consolidated = False
        self._upsert_memory(memory)
    
    def _upsert_memory(self, memory: MemoryUnit) -> None:
        """Insert or update a memory"""
        import numpy as np
        
        sql = """
            INSERT INTO memories (
                id, granularity, raw_text, summary, emotional_gist,
                embedding, gist_embedding, parent_id, children_ids,
                created_at, last_recalled, is_consolidated, consolidation_level,
                strength, recall_count, recall_history, metadata
            ) VALUES (
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s, %s, %s
            )
            ON CONFLICT (id) DO UPDATE SET
                raw_text = EXCLUDED.raw_text,
                summary = EXCLUDED.summary,
                emotional_gist = EXCLUDED.emotional_gist,
                embedding = EXCLUDED.embedding,
                gist_embedding = EXCLUDED.gist_embedding,
                parent_id = EXCLUDED.parent_id,
                children_ids = EXCLUDED.children_ids,
                last_recalled = EXCLUDED.last_recalled,
                is_consolidated = EXCLUDED.is_consolidated,
                consolidation_level = EXCLUDED.consolidation_level,
                strength = EXCLUDED.strength,
                recall_count = EXCLUDED.recall_count,
                recall_history = EXCLUDED.recall_history,
                metadata = EXCLUDED.metadata
        """
        
        # Convert embeddings to numpy arrays for pgvector
        embedding = np.array(memory.content.embedding, dtype=np.float32)
        gist_embedding = np.array(memory.content.gist_embedding, dtype=np.float32)
        
        # Serialize recall history
        recall_history_json = json.dumps([
            {
                "timestamp": e.timestamp.isoformat(),
                "trigger_context": e.trigger_context,
                "contamination_intensity": e.contamination_intensity,
                "changes": e.changes,
            }
            for e in memory.recall_history
        ])
        
        with self.cursor() as cur:
            cur.execute(sql, (
                str(memory.id),
                memory.granularity.value,
                memory.content.raw_text,
                memory.content.summary,
                json.dumps(memory.content.emotional_gist.to_dict()),
                embedding,
                gist_embedding,
                str(memory.parent_id) if memory.parent_id else None,
                [str(cid) for cid in memory.children_ids],
                memory.created_at,
                memory.last_recalled,
                memory.is_consolidated,
                memory.consolidation_level.value,
                memory.strength,
                memory.recall_count,
                recall_history_json,
                json.dumps(memory.metadata),
            ))
    
    def get(self, memory_id: UUID) -> MemoryUnit | None:
        """Get a specific memory by ID"""
        sql = "SELECT * FROM memories WHERE id = %s"
        with self.cursor(commit=False) as cur:
            cur.execute(sql, (str(memory_id),))
            row = cur.fetchone()
            return self._row_to_memory(row) if row else None
    
    def update(self, memory: MemoryUnit) -> None:
        """Update an existing memory"""
        self._upsert_memory(memory)
    
    def delete(self, memory_id: UUID) -> None:
        """Delete a memory (associations cascade)"""
        sql = "DELETE FROM memories WHERE id = %s"
        with self.cursor() as cur:
            cur.execute(sql, (str(memory_id),))
    
    def get_working_memory(self) -> list[MemoryUnit]:
        """Get all working memory"""
        sql = """
            SELECT * FROM memories 
            WHERE is_consolidated = FALSE 
            ORDER BY created_at ASC
        """
        with self.cursor(commit=False) as cur:
            cur.execute(sql)
            return [self._row_to_memory(row) for row in cur.fetchall()]
    
    def clear_working_memory(self) -> None:
        """Clear working memory"""
        sql = "DELETE FROM memories WHERE is_consolidated = FALSE"
        with self.cursor() as cur:
            cur.execute(sql)
    
    def promote_to_longterm(self, memory_id: UUID, level: ConsolidationLevel) -> None:
        """Move memory from working to long-term"""
        sql = """
            UPDATE memories 
            SET is_consolidated = TRUE, consolidation_level = %s
            WHERE id = %s
        """
        with self.cursor() as cur:
            cur.execute(sql, (level.value, str(memory_id)))
    
    # ==================== Search Operations ====================
    
    def similarity_search(
        self,
        embedding: list[float],
        k: int = 10,
        index: str = "content",
        min_strength: float = 0.0,
        include_working: bool = True,
        filters: dict | None = None,
    ) -> list[tuple[MemoryUnit, float]]:
        """Vector similarity search using pgvector"""
        import numpy as np
        
        embedding_col = "embedding" if index == "content" else "gist_embedding"
        embedding_array = np.array(embedding, dtype=np.float32)
        
        # Build WHERE clause
        conditions = ["strength >= %s"]
        params = [min_strength]
        
        if not include_working:
            conditions.append("is_consolidated = TRUE")
        
        if filters:
            for key, value in filters.items():
                conditions.append(f"metadata->>%s = %s")
                params.extend([key, str(value)])
        
        where_clause = " AND ".join(conditions)
        
        # Cosine similarity: 1 - cosine_distance
        sql = f"""
            SELECT *, 1 - ({embedding_col} <=> %s) as similarity
            FROM memories
            WHERE {where_clause}
            ORDER BY {embedding_col} <=> %s
            LIMIT %s
        """
        
        params = [embedding_array] + params + [embedding_array, k]
        
        with self.cursor(commit=False) as cur:
            cur.execute(sql, params)
            results = []
            for row in cur.fetchall():
                memory = self._row_to_memory(row)
                similarity = float(row['similarity'])
                results.append((memory, similarity))
            return results
    
    def get_recent(
        self,
        n: int = 10,
        include_working: bool = True,
        since: datetime | None = None,
    ) -> list[MemoryUnit]:
        """Get most recent memories"""
        conditions = []
        params = []
        
        if not include_working:
            conditions.append("is_consolidated = TRUE")
        
        if since:
            conditions.append("created_at >= %s")
            params.append(since)
        
        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        
        sql = f"""
            SELECT * FROM memories
            {where_clause}
            ORDER BY created_at DESC
            LIMIT %s
        """
        params.append(n)
        
        with self.cursor(commit=False) as cur:
            cur.execute(sql, params)
            return [self._row_to_memory(row) for row in cur.fetchall()]
    
    # ==================== Association Operations ====================
    
    def save_association(self, association: Association) -> None:
        """Save an association"""
        sql = """
            INSERT INTO associations (
                id, source_id, target_id, association_type,
                strength, created_at, last_activated, activation_count, metadata
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (source_id, target_id, association_type) DO UPDATE SET
                strength = GREATEST(associations.strength, EXCLUDED.strength),
                last_activated = EXCLUDED.last_activated,
                activation_count = associations.activation_count + 1
        """
        with self.cursor() as cur:
            cur.execute(sql, (
                str(association.id),
                str(association.source_id),
                str(association.target_id),
                association.association_type.value,
                association.strength,
                association.created_at,
                association.last_activated,
                association.activation_count,
                json.dumps(association.metadata),
            ))
    
    def get_associations(
        self,
        memory_id: UUID,
        direction: str = "both",
        association_types: list[AssociationType] | None = None,
        min_strength: float = 0.0,
    ) -> list[Association]:
        """Get associations for a memory"""
        conditions = ["strength >= %s"]
        params = [min_strength]
        
        if direction == "outgoing":
            conditions.append("source_id = %s")
            params.append(str(memory_id))
        elif direction == "incoming":
            conditions.append("target_id = %s")
            params.append(str(memory_id))
        else:  # both
            conditions.append("(source_id = %s OR target_id = %s)")
            params.extend([str(memory_id), str(memory_id)])
        
        if association_types:
            placeholders = ", ".join(["%s"] * len(association_types))
            conditions.append(f"association_type IN ({placeholders})")
            params.extend([at.value for at in association_types])
        
        sql = f"""
            SELECT * FROM associations
            WHERE {' AND '.join(conditions)}
            ORDER BY strength DESC
        """
        
        with self.cursor(commit=False) as cur:
            cur.execute(sql, params)
            return [self._row_to_association(row) for row in cur.fetchall()]
    
    def get_associated_memories(
        self,
        memory_id: UUID,
        max_hops: int = 1,
        min_strength: float = 0.1,
    ) -> list[tuple[MemoryUnit, float, int]]:
        """
        Get memories associated with given memory via graph traversal.
        Uses recursive CTE for multi-hop traversal.
        """
        if max_hops == 1:
            # Simple case - direct associations only
            sql = """
                SELECT m.*, a.strength as assoc_strength
                FROM associations a
                JOIN memories m ON (
                    (a.source_id = %s AND a.target_id = m.id) OR
                    (a.target_id = %s AND a.source_id = m.id)
                )
                WHERE a.strength >= %s AND m.id != %s
                ORDER BY a.strength DESC
            """
            params = [str(memory_id)] * 3 + [min_strength]
            
            with self.cursor(commit=False) as cur:
                cur.execute(sql, params)
                results = []
                for row in cur.fetchall():
                    memory = self._row_to_memory(row)
                    strength = float(row['assoc_strength'])
                    results.append((memory, strength, 1))
                return results
        
        # Multi-hop: use recursive CTE
        sql = """
            WITH RECURSIVE connected AS (
                -- Base case: direct connections
                SELECT 
                    CASE WHEN source_id = %s THEN target_id ELSE source_id END as memory_id,
                    strength as path_strength,
                    1 as hops,
                    ARRAY[%s::uuid] as visited
                FROM associations
                WHERE (source_id = %s OR target_id = %s) AND strength >= %s
                
                UNION
                
                -- Recursive case: follow associations
                SELECT
                    CASE WHEN a.source_id = c.memory_id THEN a.target_id ELSE a.source_id END,
                    c.path_strength * a.strength,
                    c.hops + 1,
                    c.visited || c.memory_id
                FROM connected c
                JOIN associations a ON (a.source_id = c.memory_id OR a.target_id = c.memory_id)
                WHERE c.hops < %s 
                    AND a.strength >= %s
                    AND NOT (CASE WHEN a.source_id = c.memory_id THEN a.target_id ELSE a.source_id END = ANY(c.visited))
            )
            SELECT DISTINCT ON (m.id) m.*, c.path_strength, c.hops
            FROM connected c
            JOIN memories m ON m.id = c.memory_id
            WHERE m.id != %s
            ORDER BY m.id, c.path_strength DESC
        """
        
        params = [
            str(memory_id), str(memory_id), str(memory_id), str(memory_id), min_strength,
            max_hops, min_strength, str(memory_id)
        ]
        
        with self.cursor(commit=False) as cur:
            cur.execute(sql, params)
            results = []
            for row in cur.fetchall():
                memory = self._row_to_memory(row)
                strength = float(row['path_strength'])
                hops = int(row['hops'])
                results.append((memory, strength, hops))
            return sorted(results, key=lambda x: -x[1])  # Sort by strength desc
    
    def update_association(self, association: Association) -> None:
        """Update an existing association"""
        sql = """
            UPDATE associations SET
                strength = %s,
                last_activated = %s,
                activation_count = %s,
                metadata = %s
            WHERE id = %s
        """
        with self.cursor() as cur:
            cur.execute(sql, (
                association.strength,
                association.last_activated,
                association.activation_count,
                json.dumps(association.metadata),
                str(association.id),
            ))
    
    def activate_association(self, association_id: UUID) -> None:
        """Record that an association was activated"""
        sql = """
            UPDATE associations SET
                last_activated = NOW(),
                activation_count = activation_count + 1,
                strength = LEAST(strength * 1.1, 1.0)
            WHERE id = %s
        """
        with self.cursor() as cur:
            cur.execute(sql, (str(association_id),))
    
    # ==================== Decay Operations ====================
    
    def apply_decay(
        self,
        config: DecayConfig,
        reference_time: datetime | None = None,
    ) -> tuple[int, int]:
        """
        Apply exponential decay to memories and associations.
        
        strength_new = strength_old * 0.5^(days_elapsed / half_life)
        """
        ref_time = reference_time or datetime.now(timezone.utc)
        
        # Decay memories
        # Using last_recalled if available, otherwise created_at
        memory_sql = """
            UPDATE memories SET
                strength = strength * POWER(0.5, 
                    EXTRACT(EPOCH FROM (%s - COALESCE(last_recalled, created_at))) / 86400.0 / %s
                )
            WHERE strength > %s
            RETURNING id
        """
        
        with self.cursor() as cur:
            cur.execute(memory_sql, (ref_time, config.memory_half_life_days, config.min_strength))
            memories_affected = cur.rowcount
        
        # Decay associations
        assoc_sql = """
            UPDATE associations SET
                strength = strength * POWER(0.5,
                    EXTRACT(EPOCH FROM (%s - last_activated)) / 86400.0 / %s
                )
            WHERE strength > %s
            RETURNING id
        """
        
        with self.cursor() as cur:
            cur.execute(assoc_sql, (ref_time, config.association_half_life_days, config.min_strength))
            associations_affected = cur.rowcount
        
        return memories_affected, associations_affected
    
    def cleanup_weak(self, min_strength: float = 0.01) -> tuple[int, int]:
        """Remove very weak memories and associations"""
        # Delete weak associations first (foreign key constraint)
        assoc_sql = "DELETE FROM associations WHERE strength < %s RETURNING id"
        with self.cursor() as cur:
            cur.execute(assoc_sql, (min_strength,))
            assoc_deleted = cur.rowcount
        
        # Delete weak memories
        memory_sql = "DELETE FROM memories WHERE strength < %s AND is_consolidated = TRUE RETURNING id"
        with self.cursor() as cur:
            cur.execute(memory_sql, (min_strength,))
            memories_deleted = cur.rowcount
        
        return memories_deleted, assoc_deleted
    
    # ==================== Iteration ====================
    
    def iter_memories(
        self,
        min_strength: float = 0.0,
        consolidated_only: bool = False,
        batch_size: int = 100,
    ) -> Iterator[MemoryUnit]:
        """Efficiently iterate over all memories"""
        conditions = ["strength >= %s"]
        params = [min_strength]
        
        if consolidated_only:
            conditions.append("is_consolidated = TRUE")
        
        where_clause = " AND ".join(conditions)
        
        sql = f"""
            SELECT * FROM memories
            WHERE {where_clause}
            ORDER BY created_at
        """
        
        # Use server-side cursor for memory efficiency
        with self.conn.cursor(name='memory_iter', cursor_factory=RealDictCursor) as cur:
            cur.itersize = batch_size
            cur.execute(sql, params)
            for row in cur:
                yield self._row_to_memory(row)
    
    # ==================== Stats ====================
    
    def get_stats(self) -> dict:
        """Get storage statistics"""
        sql = """
            SELECT
                COUNT(*) as total_memories,
                COUNT(*) FILTER (WHERE is_consolidated = FALSE) as working_memories,
                COUNT(*) FILTER (WHERE is_consolidated = TRUE) as consolidated_memories,
                AVG(strength) as avg_memory_strength,
                (SELECT COUNT(*) FROM associations) as total_associations,
                (SELECT AVG(strength) FROM associations) as avg_association_strength
            FROM memories
        """
        with self.cursor(commit=False) as cur:
            cur.execute(sql)
            row = cur.fetchone()
            return {
                "total_memories": row['total_memories'],
                "working_memories": row['working_memories'],
                "consolidated_memories": row['consolidated_memories'],
                "avg_memory_strength": float(row['avg_memory_strength'] or 0),
                "total_associations": row['total_associations'],
                "avg_association_strength": float(row['avg_association_strength'] or 0),
            }
    
    # ==================== Helper Methods ====================
    
    def _row_to_memory(self, row: dict) -> MemoryUnit:
        """Convert database row to MemoryUnit"""
        # Parse emotional gist
        gist_data = row['emotional_gist']
        if isinstance(gist_data, str):
            gist_data = json.loads(gist_data)
        emotional_gist = EmotionalGist.from_dict(gist_data)
        
        # Parse recall history
        recall_history_data = row.get('recall_history', [])
        if isinstance(recall_history_data, str):
            recall_history_data = json.loads(recall_history_data)
        recall_history = [
            RecallEvent(
                timestamp=datetime.fromisoformat(e['timestamp']),
                trigger_context=e['trigger_context'],
                contamination_intensity=e['contamination_intensity'],
                changes=e['changes'],
            )
            for e in recall_history_data
        ]
        
        # Parse metadata
        metadata = row.get('metadata', {})
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        
        # Build content
        content = MemoryContent(
            raw_text=row['raw_text'],
            summary=row['summary'],
            emotional_gist=emotional_gist,
            embedding=list(row['embedding']) if row['embedding'] else [],
            gist_embedding=list(row['gist_embedding']) if row['gist_embedding'] else [],
        )
        
        # Parse children_ids
        children_ids = row.get('children_ids', [])
        if children_ids:
            children_ids = [UUID(cid) for cid in children_ids]
        
        return MemoryUnit(
            id=UUID(row['id']) if isinstance(row['id'], str) else row['id'],
            granularity=Granularity(row['granularity']),
            content=content,
            parent_id=UUID(row['parent_id']) if row.get('parent_id') else None,
            children_ids=children_ids,
            created_at=row['created_at'],
            last_recalled=row.get('last_recalled'),
            is_consolidated=row['is_consolidated'],
            consolidation_level=ConsolidationLevel(row['consolidation_level']),
            strength=float(row['strength']),
            recall_count=int(row['recall_count']),
            recall_history=recall_history,
            metadata=metadata,
        )
    
    def _row_to_association(self, row: dict) -> Association:
        """Convert database row to Association"""
        metadata = row.get('metadata', {})
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        
        return Association(
            id=UUID(row['id']) if isinstance(row['id'], str) else row['id'],
            source_id=UUID(row['source_id']) if isinstance(row['source_id'], str) else row['source_id'],
            target_id=UUID(row['target_id']) if isinstance(row['target_id'], str) else row['target_id'],
            association_type=AssociationType(row['association_type']),
            strength=float(row['strength']),
            created_at=row['created_at'],
            last_activated=row['last_activated'],
            activation_count=int(row['activation_count']),
            metadata=metadata,
        )


# ==================== Factory Function ====================

def create_postgres_storage(
    connection_string: str,
    embedding_dim: int = 1536,
    auto_initialize: bool = True,
) -> PostgresStorage:
    """
    Factory function to create and optionally initialize PostgreSQL storage.
    
    Args:
        connection_string: PostgreSQL connection string
        embedding_dim: Dimension of embedding vectors
        auto_initialize: Whether to create tables automatically
        
    Returns:
        Initialized PostgresStorage instance
        
    Example:
        storage = create_postgres_storage(
            "postgresql://user:pass@localhost/memories",
            embedding_dim=1536
        )
    """
    storage = PostgresStorage(connection_string, embedding_dim)
    if auto_initialize:
        storage.initialize()
    return storage
