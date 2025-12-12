"""
SQLite + sqlite-vss storage backend.

This is the recommended development/testing backend - zero external dependencies.
For production with significant scale, use PostgreSQL + pgvector.

Requirements:
    pip install sqlite-vss numpy

The sqlite-vss extension provides vector similarity search.
If sqlite-vss is not available, falls back to brute-force search (slower but works).

Usage:
    storage = SQLiteStorage("./memory.db")
    storage.initialize()
"""

import json
import math
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator
from uuid import UUID

import numpy as np

# Try to import sqlite-vss, fall back to brute force if not available
try:
    import sqlite_vss
    HAS_VSS = True
except ImportError:
    HAS_VSS = False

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


# Adapter for UUID
sqlite3.register_adapter(UUID, lambda u: str(u))
sqlite3.register_converter("UUID", lambda b: UUID(b.decode()))


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors"""
    a_arr = np.array(a)
    b_arr = np.array(b)
    return float(np.dot(a_arr, b_arr) / (np.linalg.norm(a_arr) * np.linalg.norm(b_arr) + 1e-9))


SCHEMA_SQL = """
-- Main memories table
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    granularity TEXT NOT NULL,
    
    -- Content fields
    raw_text TEXT,
    summary TEXT,
    emotional_gist TEXT NOT NULL,  -- JSON
    
    -- Embeddings stored as JSON arrays
    embedding TEXT,      -- JSON array
    gist_embedding TEXT, -- JSON array
    
    -- Hierarchy
    parent_id TEXT REFERENCES memories(id) ON DELETE SET NULL,
    children_ids TEXT DEFAULT '[]',  -- JSON array
    
    -- Temporal
    created_at TEXT NOT NULL,
    last_recalled TEXT,
    
    -- Consolidation
    is_consolidated INTEGER NOT NULL DEFAULT 0,
    consolidation_level TEXT NOT NULL DEFAULT 'full',
    
    -- Strength and recall
    strength REAL NOT NULL DEFAULT 1.0,
    recall_count INTEGER NOT NULL DEFAULT 0,
    recall_history TEXT DEFAULT '[]',  -- JSON array
    
    -- Flexible metadata
    metadata TEXT DEFAULT '{}'  -- JSON
);

-- Associations table
CREATE TABLE IF NOT EXISTS associations (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    target_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    association_type TEXT NOT NULL,
    strength REAL NOT NULL DEFAULT 1.0,
    created_at TEXT NOT NULL,
    last_activated TEXT NOT NULL,
    activation_count INTEGER NOT NULL DEFAULT 1,
    metadata TEXT DEFAULT '{}',
    
    UNIQUE(source_id, target_id, association_type)
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_memories_consolidated ON memories(is_consolidated);
CREATE INDEX IF NOT EXISTS idx_memories_strength ON memories(strength);
CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at);

CREATE INDEX IF NOT EXISTS idx_associations_source ON associations(source_id);
CREATE INDEX IF NOT EXISTS idx_associations_target ON associations(target_id);
CREATE INDEX IF NOT EXISTS idx_associations_strength ON associations(strength);
"""

VSS_SCHEMA_SQL = """
-- Virtual tables for vector search (only if sqlite-vss available)
CREATE VIRTUAL TABLE IF NOT EXISTS vss_content USING vss0(
    embedding({embedding_dim})
);

CREATE VIRTUAL TABLE IF NOT EXISTS vss_gist USING vss0(
    embedding({embedding_dim})
);

-- Mapping table to link vss rowids to memory ids
CREATE TABLE IF NOT EXISTS vss_mapping (
    memory_id TEXT PRIMARY KEY,
    vss_content_rowid INTEGER,
    vss_gist_rowid INTEGER
);
"""


class SQLiteStorage(StorageBackend):
    """
    SQLite storage backend with optional sqlite-vss for vector search.
    
    This backend is ideal for:
    - Local development and testing
    - Small to medium datasets
    - Embedded applications
    - Quick prototyping
    
    For production scale, use PostgresStorage instead.
    
    Usage:
        # In-memory (testing)
        storage = SQLiteStorage(":memory:")
        
        # File-based
        storage = SQLiteStorage("./memory.db")
        storage.initialize()
    """
    
    def __init__(
        self,
        db_path: str,
        embedding_dim: int = 1536,
    ):
        """
        Initialize SQLite storage.
        
        Args:
            db_path: Path to SQLite database file, or ":memory:" for in-memory
            embedding_dim: Dimension of embedding vectors
        """
        self.db_path = db_path
        self.embedding_dim = embedding_dim
        self._conn = None
        self._has_vss = HAS_VSS
    
    @property
    def conn(self) -> sqlite3.Connection:
        """Get or create connection"""
        if self._conn is None:
            self._conn = sqlite3.connect(
                self.db_path,
                detect_types=sqlite3.PARSE_DECLTYPES,
            )
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA foreign_keys = ON")
            
            # Load sqlite-vss extension if available
            if self._has_vss:
                try:
                    self._conn.enable_load_extension(True)
                    sqlite_vss.load(self._conn)
                except Exception as e:
                    print(f"Warning: Could not load sqlite-vss: {e}")
                    self._has_vss = False
        
        return self._conn
    
    @contextmanager
    def cursor(self, commit: bool = True):
        """Context manager for cursor with auto-commit"""
        cur = self.conn.cursor()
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
        with self.cursor() as cur:
            cur.executescript(SCHEMA_SQL)
            
            if self._has_vss:
                try:
                    vss_schema = VSS_SCHEMA_SQL.format(embedding_dim=self.embedding_dim)
                    cur.executescript(vss_schema)
                except Exception as e:
                    print(f"Warning: Could not create VSS tables: {e}")
                    self._has_vss = False
    
    def close(self) -> None:
        """Close database connection"""
        if self._conn:
            self._conn.close()
            self._conn = None
    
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
        sql = """
            INSERT OR REPLACE INTO memories (
                id, granularity, raw_text, summary, emotional_gist,
                embedding, gist_embedding, parent_id, children_ids,
                created_at, last_recalled, is_consolidated, consolidation_level,
                strength, recall_count, recall_history, metadata
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        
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
                json.dumps(memory.content.embedding),
                json.dumps(memory.content.gist_embedding),
                str(memory.parent_id) if memory.parent_id else None,
                json.dumps([str(cid) for cid in memory.children_ids]),
                memory.created_at.isoformat(),
                memory.last_recalled.isoformat() if memory.last_recalled else None,
                1 if memory.is_consolidated else 0,
                memory.consolidation_level.value,
                memory.strength,
                memory.recall_count,
                recall_history_json,
                json.dumps(memory.metadata),
            ))
            
            # Update VSS index if available
            if self._has_vss:
                self._update_vss_index(cur, memory)
    
    def _update_vss_index(self, cur, memory: MemoryUnit) -> None:
        """Update vector search indexes"""
        # Check if mapping exists
        cur.execute("SELECT * FROM vss_mapping WHERE memory_id = ?", (str(memory.id),))
        existing = cur.fetchone()
        
        embedding_json = json.dumps(memory.content.embedding)
        gist_json = json.dumps(memory.content.gist_embedding)
        
        if existing:
            # Update existing entries
            cur.execute(
                "UPDATE vss_content SET embedding = ? WHERE rowid = ?",
                (embedding_json, existing['vss_content_rowid'])
            )
            cur.execute(
                "UPDATE vss_gist SET embedding = ? WHERE rowid = ?",
                (gist_json, existing['vss_gist_rowid'])
            )
        else:
            # Insert new entries
            cur.execute("INSERT INTO vss_content(embedding) VALUES (?)", (embedding_json,))
            content_rowid = cur.lastrowid
            cur.execute("INSERT INTO vss_gist(embedding) VALUES (?)", (gist_json,))
            gist_rowid = cur.lastrowid
            cur.execute(
                "INSERT INTO vss_mapping(memory_id, vss_content_rowid, vss_gist_rowid) VALUES (?, ?, ?)",
                (str(memory.id), content_rowid, gist_rowid)
            )
    
    def get(self, memory_id: UUID) -> MemoryUnit | None:
        """Get a specific memory by ID"""
        sql = "SELECT * FROM memories WHERE id = ?"
        with self.cursor(commit=False) as cur:
            cur.execute(sql, (str(memory_id),))
            row = cur.fetchone()
            return self._row_to_memory(dict(row)) if row else None
    
    def update(self, memory: MemoryUnit) -> None:
        """Update an existing memory"""
        self._upsert_memory(memory)
    
    def delete(self, memory_id: UUID) -> None:
        """Delete a memory"""
        with self.cursor() as cur:
            # Delete from VSS if available
            if self._has_vss:
                cur.execute("SELECT * FROM vss_mapping WHERE memory_id = ?", (str(memory_id),))
                mapping = cur.fetchone()
                if mapping:
                    cur.execute("DELETE FROM vss_content WHERE rowid = ?", (mapping['vss_content_rowid'],))
                    cur.execute("DELETE FROM vss_gist WHERE rowid = ?", (mapping['vss_gist_rowid'],))
                    cur.execute("DELETE FROM vss_mapping WHERE memory_id = ?", (str(memory_id),))
            
            cur.execute("DELETE FROM memories WHERE id = ?", (str(memory_id),))
    
    def get_working_memory(self) -> list[MemoryUnit]:
        """Get all working memory"""
        sql = "SELECT * FROM memories WHERE is_consolidated = 0 ORDER BY created_at ASC"
        with self.cursor(commit=False) as cur:
            cur.execute(sql)
            return [self._row_to_memory(dict(row)) for row in cur.fetchall()]
    
    def clear_working_memory(self) -> None:
        """Clear working memory"""
        with self.cursor() as cur:
            if self._has_vss:
                # Get IDs first
                cur.execute("SELECT id FROM memories WHERE is_consolidated = 0")
                for row in cur.fetchall():
                    self._delete_vss_entry(cur, row['id'])
            
            cur.execute("DELETE FROM memories WHERE is_consolidated = 0")
    
    def _delete_vss_entry(self, cur, memory_id: str) -> None:
        """Delete VSS entries for a memory"""
        cur.execute("SELECT * FROM vss_mapping WHERE memory_id = ?", (memory_id,))
        mapping = cur.fetchone()
        if mapping:
            cur.execute("DELETE FROM vss_content WHERE rowid = ?", (mapping['vss_content_rowid'],))
            cur.execute("DELETE FROM vss_gist WHERE rowid = ?", (mapping['vss_gist_rowid'],))
            cur.execute("DELETE FROM vss_mapping WHERE memory_id = ?", (memory_id,))
    
    def promote_to_longterm(self, memory_id: UUID, level: ConsolidationLevel) -> None:
        """Move memory from working to long-term"""
        sql = "UPDATE memories SET is_consolidated = 1, consolidation_level = ? WHERE id = ?"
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
        """Vector similarity search"""
        if self._has_vss:
            return self._vss_search(embedding, k, index, min_strength, include_working, filters)
        else:
            return self._brute_force_search(embedding, k, index, min_strength, include_working, filters)
    
    def _vss_search(
        self,
        embedding: list[float],
        k: int,
        index: str,
        min_strength: float,
        include_working: bool,
        filters: dict | None,
    ) -> list[tuple[MemoryUnit, float]]:
        """Vector search using sqlite-vss"""
        vss_table = "vss_content" if index == "content" else "vss_gist"
        rowid_col = "vss_content_rowid" if index == "content" else "vss_gist_rowid"
        
        # Build filter conditions
        conditions = ["m.strength >= ?"]
        params = [min_strength]
        
        if not include_working:
            conditions.append("m.is_consolidated = 1")
        
        where_clause = " AND ".join(conditions)
        
        # SQLite-vss returns distance, we want similarity
        sql = f"""
            SELECT m.*, v.distance
            FROM {vss_table} v
            JOIN vss_mapping vm ON v.rowid = vm.{rowid_col}
            JOIN memories m ON vm.memory_id = m.id
            WHERE vss_search(v.embedding, ?)
            AND {where_clause}
            ORDER BY v.distance ASC
            LIMIT ?
        """
        
        params = [json.dumps(embedding), min_strength] + params[1:] + [k]
        
        with self.cursor(commit=False) as cur:
            cur.execute(sql, params)
            results = []
            for row in cur.fetchall():
                row_dict = dict(row)
                memory = self._row_to_memory(row_dict)
                # Convert distance to similarity (assuming L2 distance)
                similarity = 1.0 / (1.0 + row_dict['distance'])
                results.append((memory, similarity))
            return results
    
    def _brute_force_search(
        self,
        embedding: list[float],
        k: int,
        index: str,
        min_strength: float,
        include_working: bool,
        filters: dict | None,
    ) -> list[tuple[MemoryUnit, float]]:
        """Brute force search when VSS not available"""
        embedding_col = "embedding" if index == "content" else "gist_embedding"
        
        conditions = ["strength >= ?"]
        params = [min_strength]
        
        if not include_working:
            conditions.append("is_consolidated = 1")
        
        where_clause = " AND ".join(conditions)
        
        sql = f"SELECT * FROM memories WHERE {where_clause}"
        
        with self.cursor(commit=False) as cur:
            cur.execute(sql, params)
            
            results = []
            for row in cur.fetchall():
                row_dict = dict(row)
                memory = self._row_to_memory(row_dict)
                mem_embedding = json.loads(row_dict[embedding_col])
                if mem_embedding:
                    sim = cosine_similarity(embedding, mem_embedding)
                    results.append((memory, sim))
            
            # Sort by similarity and take top k
            results.sort(key=lambda x: -x[1])
            return results[:k]
    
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
            conditions.append("is_consolidated = 1")
        
        if since:
            conditions.append("created_at >= ?")
            params.append(since.isoformat())
        
        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        
        sql = f"SELECT * FROM memories {where_clause} ORDER BY created_at DESC LIMIT ?"
        params.append(n)
        
        with self.cursor(commit=False) as cur:
            cur.execute(sql, params)
            return [self._row_to_memory(dict(row)) for row in cur.fetchall()]
    
    # ==================== Association Operations ====================
    
    def save_association(self, association: Association) -> None:
        """Save an association"""
        sql = """
            INSERT INTO associations (
                id, source_id, target_id, association_type,
                strength, created_at, last_activated, activation_count, metadata
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_id, target_id, association_type) DO UPDATE SET
                strength = MAX(associations.strength, excluded.strength),
                last_activated = excluded.last_activated,
                activation_count = associations.activation_count + 1
        """
        with self.cursor() as cur:
            cur.execute(sql, (
                str(association.id),
                str(association.source_id),
                str(association.target_id),
                association.association_type.value,
                association.strength,
                association.created_at.isoformat(),
                association.last_activated.isoformat(),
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
        conditions = ["strength >= ?"]
        params = [min_strength]
        
        if direction == "outgoing":
            conditions.append("source_id = ?")
            params.append(str(memory_id))
        elif direction == "incoming":
            conditions.append("target_id = ?")
            params.append(str(memory_id))
        else:
            conditions.append("(source_id = ? OR target_id = ?)")
            params.extend([str(memory_id), str(memory_id)])
        
        if association_types:
            placeholders = ", ".join(["?"] * len(association_types))
            conditions.append(f"association_type IN ({placeholders})")
            params.extend([at.value for at in association_types])
        
        sql = f"SELECT * FROM associations WHERE {' AND '.join(conditions)} ORDER BY strength DESC"
        
        with self.cursor(commit=False) as cur:
            cur.execute(sql, params)
            return [self._row_to_association(dict(row)) for row in cur.fetchall()]
    
    def get_associated_memories(
        self,
        memory_id: UUID,
        max_hops: int = 1,
        min_strength: float = 0.1,
    ) -> list[tuple[MemoryUnit, float, int]]:
        """Get memories associated with given memory"""
        if max_hops == 1:
            # Simple direct associations
            sql = """
                SELECT m.*, a.strength as assoc_strength
                FROM associations a
                JOIN memories m ON (
                    (a.source_id = ? AND a.target_id = m.id) OR
                    (a.target_id = ? AND a.source_id = m.id)
                )
                WHERE a.strength >= ? AND m.id != ?
                ORDER BY a.strength DESC
            """
            params = [str(memory_id), str(memory_id), min_strength, str(memory_id)]
            
            with self.cursor(commit=False) as cur:
                cur.execute(sql, params)
                results = []
                for row in cur.fetchall():
                    row_dict = dict(row)
                    memory = self._row_to_memory(row_dict)
                    strength = float(row_dict['assoc_strength'])
                    results.append((memory, strength, 1))
                return results
        
        # Multi-hop: BFS traversal
        visited = {str(memory_id)}
        results = []
        current_level = [str(memory_id)]
        
        for hop in range(1, max_hops + 1):
            next_level = []
            for mid in current_level:
                sql = """
                    SELECT m.*, a.strength as assoc_strength
                    FROM associations a
                    JOIN memories m ON (
                        (a.source_id = ? AND a.target_id = m.id) OR
                        (a.target_id = ? AND a.source_id = m.id)
                    )
                    WHERE a.strength >= ?
                """
                with self.cursor(commit=False) as cur:
                    cur.execute(sql, (mid, mid, min_strength))
                    for row in cur.fetchall():
                        row_dict = dict(row)
                        mem_id = row_dict['id']
                        if mem_id not in visited:
                            visited.add(mem_id)
                            next_level.append(mem_id)
                            memory = self._row_to_memory(row_dict)
                            strength = float(row_dict['assoc_strength'])
                            results.append((memory, strength, hop))
            
            current_level = next_level
            if not current_level:
                break
        
        return sorted(results, key=lambda x: -x[1])
    
    def update_association(self, association: Association) -> None:
        """Update an existing association"""
        sql = """
            UPDATE associations SET
                strength = ?,
                last_activated = ?,
                activation_count = ?,
                metadata = ?
            WHERE id = ?
        """
        with self.cursor() as cur:
            cur.execute(sql, (
                association.strength,
                association.last_activated.isoformat(),
                association.activation_count,
                json.dumps(association.metadata),
                str(association.id),
            ))
    
    def activate_association(self, association_id: UUID) -> None:
        """Record that an association was activated"""
        sql = """
            UPDATE associations SET
                last_activated = ?,
                activation_count = activation_count + 1,
                strength = MIN(strength * 1.1, 1.0)
            WHERE id = ?
        """
        with self.cursor() as cur:
            cur.execute(sql, (datetime.now(timezone.utc).isoformat(), str(association_id)))
    
    # ==================== Decay Operations ====================
    
    def apply_decay(
        self,
        config: DecayConfig,
        reference_time: datetime | None = None,
    ) -> tuple[int, int]:
        """Apply time-based decay"""
        ref_time = reference_time or datetime.now(timezone.utc)
        
        # SQLite doesn't have great date math, so we'll do this in Python
        memories_affected = 0
        associations_affected = 0
        
        # Decay memories
        with self.cursor() as cur:
            cur.execute("SELECT id, created_at, last_recalled, strength FROM memories WHERE strength > ?", 
                       (config.min_strength,))
            
            for row in cur.fetchall():
                row_dict = dict(row)
                ref_date = row_dict['last_recalled'] or row_dict['created_at']
                if isinstance(ref_date, str):
                    ref_date = datetime.fromisoformat(ref_date)
                
                # Ensure timezone-aware for comparison
                if ref_date.tzinfo is None:
                    ref_date = ref_date.replace(tzinfo=timezone.utc)
                if ref_time.tzinfo is None:
                    ref_time = ref_time.replace(tzinfo=timezone.utc)
                
                days_elapsed = (ref_time - ref_date).total_seconds() / 86400.0
                decay_factor = math.pow(0.5, days_elapsed / config.memory_half_life_days)
                new_strength = row_dict['strength'] * decay_factor
                
                if new_strength != row_dict['strength']:
                    cur.execute("UPDATE memories SET strength = ? WHERE id = ?", 
                               (new_strength, row_dict['id']))
                    memories_affected += 1
        
        # Decay associations
        with self.cursor() as cur:
            cur.execute("SELECT id, last_activated, strength FROM associations WHERE strength > ?",
                       (config.min_strength,))
            
            for row in cur.fetchall():
                row_dict = dict(row)
                last_activated = row_dict['last_activated']
                if isinstance(last_activated, str):
                    last_activated = datetime.fromisoformat(last_activated)
                
                # Ensure timezone-aware for comparison
                if last_activated.tzinfo is None:
                    last_activated = last_activated.replace(tzinfo=timezone.utc)
                
                days_elapsed = (ref_time - last_activated).total_seconds() / 86400.0
                decay_factor = math.pow(0.5, days_elapsed / config.association_half_life_days)
                new_strength = row_dict['strength'] * decay_factor
                
                if new_strength != row_dict['strength']:
                    cur.execute("UPDATE associations SET strength = ? WHERE id = ?",
                               (new_strength, row_dict['id']))
                    associations_affected += 1
        
        return memories_affected, associations_affected
    
    def cleanup_weak(self, min_strength: float = 0.01) -> tuple[int, int]:
        """Remove very weak memories and associations"""
        with self.cursor() as cur:
            # Associations first (foreign key)
            cur.execute("DELETE FROM associations WHERE strength < ?", (min_strength,))
            assoc_deleted = cur.rowcount
            
            # Memories
            cur.execute("DELETE FROM memories WHERE strength < ? AND is_consolidated = 1", (min_strength,))
            memories_deleted = cur.rowcount
        
        return memories_deleted, assoc_deleted
    
    # ==================== Stats ====================
    
    def get_stats(self) -> dict:
        """Get storage statistics"""
        with self.cursor(commit=False) as cur:
            cur.execute("""
                SELECT
                    COUNT(*) as total_memories,
                    SUM(CASE WHEN is_consolidated = 0 THEN 1 ELSE 0 END) as working_memories,
                    SUM(CASE WHEN is_consolidated = 1 THEN 1 ELSE 0 END) as consolidated_memories,
                    AVG(strength) as avg_memory_strength
                FROM memories
            """)
            mem_row = dict(cur.fetchone())
            
            cur.execute("SELECT COUNT(*) as total, AVG(strength) as avg FROM associations")
            assoc_row = dict(cur.fetchone())
            
            return {
                "total_memories": mem_row['total_memories'] or 0,
                "working_memories": mem_row['working_memories'] or 0,
                "consolidated_memories": mem_row['consolidated_memories'] or 0,
                "avg_memory_strength": float(mem_row['avg_memory_strength'] or 0),
                "total_associations": assoc_row['total'] or 0,
                "avg_association_strength": float(assoc_row['avg'] or 0),
                "has_vss": self._has_vss,
            }
    
    # ==================== Helper Methods ====================
    
    def _row_to_memory(self, row: dict) -> MemoryUnit:
        """Convert database row to MemoryUnit"""
        gist_data = json.loads(row['emotional_gist'])
        emotional_gist = EmotionalGist.from_dict(gist_data)
        
        recall_history_data = json.loads(row.get('recall_history', '[]'))
        recall_history = [
            RecallEvent(
                timestamp=datetime.fromisoformat(e['timestamp']),
                trigger_context=e['trigger_context'],
                contamination_intensity=e['contamination_intensity'],
                changes=e['changes'],
            )
            for e in recall_history_data
        ]
        
        metadata = json.loads(row.get('metadata', '{}'))
        children_ids = json.loads(row.get('children_ids', '[]'))
        
        created_at = row['created_at']
        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)
        
        last_recalled = row.get('last_recalled')
        if last_recalled and isinstance(last_recalled, str):
            last_recalled = datetime.fromisoformat(last_recalled)
        
        content = MemoryContent(
            raw_text=row['raw_text'],
            summary=row['summary'],
            emotional_gist=emotional_gist,
            embedding=json.loads(row['embedding']) if row['embedding'] else [],
            gist_embedding=json.loads(row['gist_embedding']) if row['gist_embedding'] else [],
        )
        
        return MemoryUnit(
            id=UUID(row['id']),
            granularity=Granularity(row['granularity']),
            content=content,
            parent_id=UUID(row['parent_id']) if row.get('parent_id') else None,
            children_ids=[UUID(cid) for cid in children_ids],
            created_at=created_at,
            last_recalled=last_recalled,
            is_consolidated=bool(row['is_consolidated']),
            consolidation_level=ConsolidationLevel(row['consolidation_level']),
            strength=float(row['strength']),
            recall_count=int(row['recall_count']),
            recall_history=recall_history,
            metadata=metadata,
        )
    
    def _row_to_association(self, row: dict) -> Association:
        """Convert database row to Association"""
        metadata = json.loads(row.get('metadata', '{}'))
        
        created_at = row['created_at']
        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)
        
        last_activated = row['last_activated']
        if isinstance(last_activated, str):
            last_activated = datetime.fromisoformat(last_activated)
        
        return Association(
            id=UUID(row['id']),
            source_id=UUID(row['source_id']),
            target_id=UUID(row['target_id']),
            association_type=AssociationType(row['association_type']),
            strength=float(row['strength']),
            created_at=created_at,
            last_activated=last_activated,
            activation_count=int(row['activation_count']),
            metadata=metadata,
        )


def create_sqlite_storage(
    db_path: str = ":memory:",
    embedding_dim: int = 1536,
    auto_initialize: bool = True,
) -> SQLiteStorage:
    """
    Factory function to create SQLite storage.
    
    Args:
        db_path: Path to database file or ":memory:"
        embedding_dim: Dimension of embedding vectors
        auto_initialize: Whether to create tables automatically
        
    Returns:
        Initialized SQLiteStorage instance
    """
    storage = SQLiteStorage(db_path, embedding_dim)
    if auto_initialize:
        storage.initialize()
    return storage
