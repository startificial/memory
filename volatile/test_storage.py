"""
Tests for storage backends.

Run with: pytest tests/test_storage.py -v
"""

import pytest
from datetime import datetime, timedelta, timezone
from uuid import uuid4
import numpy as np

from volatile_memory.storage import create_storage, DecayConfig
from volatile_memory.core import (
    MemoryUnit,
    MemoryContent,
    EmotionalGist,
    Association,
    AssociationType,
    Granularity,
    ConsolidationLevel,
)


def create_test_memory(
    raw_text: str = "Test memory content",
    valence: float = 0.5,
    embedding_dim: int = 1536,
) -> MemoryUnit:
    """Create a test memory unit with random embeddings"""
    # Create random but normalized embeddings
    embedding = list(np.random.randn(embedding_dim).astype(float))
    embedding = [float(x / np.linalg.norm(embedding)) for x in embedding]
    
    gist_embedding = list(np.random.randn(embedding_dim).astype(float))
    gist_embedding = [float(x / np.linalg.norm(gist_embedding)) for x in gist_embedding]
    
    return MemoryUnit.create(
        content=MemoryContent(
            raw_text=raw_text,
            summary=f"Summary of: {raw_text}",
            emotional_gist=EmotionalGist(
                primary_affect="neutral",
                valence=valence,
                arousal=0.5,
                salience_tags=["test"],
                essence="A test memory",
                actors=["user"],
                topic_anchors=["testing"],
            ),
            embedding=embedding,
            gist_embedding=gist_embedding,
        ),
        granularity=Granularity.EXCHANGE,
    )


class TestSQLiteStorage:
    """Test SQLite storage backend"""
    
    @pytest.fixture
    def storage(self):
        """Create in-memory SQLite storage"""
        s = create_storage("sqlite::memory:", embedding_dim=128)
        yield s
        s.close()
    
    def test_save_and_get_memory(self, storage):
        """Test saving and retrieving a memory"""
        memory = create_test_memory("Hello world", embedding_dim=128)
        storage.save_working(memory)
        
        retrieved = storage.get(memory.id)
        assert retrieved is not None
        assert retrieved.id == memory.id
        assert retrieved.content.raw_text == "Hello world"
        assert retrieved.is_consolidated is False
    
    def test_consolidation(self, storage):
        """Test moving memory from working to long-term"""
        memory = create_test_memory(embedding_dim=128)
        storage.save_working(memory)
        
        # Should be in working memory
        working = storage.get_working_memory()
        assert len(working) == 1
        
        # Promote to long-term
        storage.promote_to_longterm(memory.id, ConsolidationLevel.PARTIAL)
        
        # Should no longer be in working memory
        working = storage.get_working_memory()
        assert len(working) == 0
        
        # But should still be retrievable
        retrieved = storage.get(memory.id)
        assert retrieved is not None
        assert retrieved.is_consolidated is True
        assert retrieved.consolidation_level == ConsolidationLevel.PARTIAL
    
    def test_similarity_search(self, storage):
        """Test vector similarity search"""
        # Create memories with distinct embeddings
        mem1 = create_test_memory("First memory", embedding_dim=128)
        mem2 = create_test_memory("Second memory", embedding_dim=128)
        
        storage.save_working(mem1)
        storage.save_working(mem2)
        
        # Search with mem1's embedding should return mem1 first
        results = storage.similarity_search(
            mem1.content.embedding,
            k=2,
            index="content",
        )
        
        assert len(results) == 2
        assert results[0][0].id == mem1.id
        assert results[0][1] > results[1][1]  # Higher similarity
    
    def test_associations(self, storage):
        """Test creating and querying associations"""
        mem1 = create_test_memory("Memory 1", embedding_dim=128)
        mem2 = create_test_memory("Memory 2", embedding_dim=128)
        
        storage.save_working(mem1)
        storage.save_working(mem2)
        
        # Create association
        assoc = Association.create(
            source_id=mem1.id,
            target_id=mem2.id,
            association_type=AssociationType.TEMPORAL,
            strength=0.8,
        )
        storage.save_association(assoc)
        
        # Query associations
        associations = storage.get_associations(mem1.id)
        assert len(associations) == 1
        assert associations[0].target_id == mem2.id
        assert associations[0].strength == 0.8
    
    def test_associated_memories(self, storage):
        """Test getting associated memories"""
        mem1 = create_test_memory("Memory 1", embedding_dim=128)
        mem2 = create_test_memory("Memory 2", embedding_dim=128)
        mem3 = create_test_memory("Memory 3", embedding_dim=128)
        
        storage.save_working(mem1)
        storage.save_working(mem2)
        storage.save_working(mem3)
        
        # Create chain: mem1 -> mem2 -> mem3
        storage.save_association(Association.create(
            source_id=mem1.id,
            target_id=mem2.id,
            association_type=AssociationType.TEMPORAL,
            strength=0.9,
        ))
        storage.save_association(Association.create(
            source_id=mem2.id,
            target_id=mem3.id,
            association_type=AssociationType.TEMPORAL,
            strength=0.8,
        ))
        
        # Single hop from mem1 should get mem2
        associated = storage.get_associated_memories(mem1.id, max_hops=1)
        assert len(associated) == 1
        assert associated[0][0].id == mem2.id
        
        # Two hops should get both mem2 and mem3
        associated = storage.get_associated_memories(mem1.id, max_hops=2)
        assert len(associated) == 2
    
    def test_decay(self, storage):
        """Test strength decay over time"""
        memory = create_test_memory(embedding_dim=128)
        memory.strength = 1.0
        storage.save_working(memory)
        
        # Apply decay as if 30 days passed (one half-life)
        config = DecayConfig(memory_half_life_days=30)
        future_time = datetime.now(timezone.utc) + timedelta(days=30)
        
        affected, _ = storage.apply_decay(config, reference_time=future_time)
        
        # Strength should be approximately halved
        retrieved = storage.get(memory.id)
        assert 0.4 < retrieved.strength < 0.6
    
    def test_stats(self, storage):
        """Test getting storage statistics"""
        # Empty stats
        stats = storage.get_stats()
        assert stats["total_memories"] == 0
        
        # Add some memories
        for i in range(5):
            storage.save_working(create_test_memory(f"Memory {i}", embedding_dim=128))
        
        stats = storage.get_stats()
        assert stats["total_memories"] == 5
        assert stats["working_memories"] == 5
        assert stats["consolidated_memories"] == 0


class TestPostgresStorage:
    """
    Test PostgreSQL storage backend.
    
    These tests require a running PostgreSQL instance with pgvector.
    Set POSTGRES_TEST_URL environment variable to run these tests.
    
    Example:
        POSTGRES_TEST_URL=postgresql://user:pass@localhost/test_memories pytest tests/test_storage.py -v -k postgres
    """
    
    @pytest.fixture
    def storage(self):
        """Create PostgreSQL storage"""
        import os
        url = os.environ.get("POSTGRES_TEST_URL")
        if not url:
            pytest.skip("POSTGRES_TEST_URL not set")
        
        s = create_storage(url, embedding_dim=128)
        yield s
        
        # Cleanup
        with s.cursor() as cur:
            cur.execute("TRUNCATE memories CASCADE")
            cur.execute("TRUNCATE associations CASCADE")
        s.close()
    
    def test_save_and_get(self, storage):
        """Test basic save and retrieve"""
        memory = create_test_memory(embedding_dim=128)
        storage.save_working(memory)
        
        retrieved = storage.get(memory.id)
        assert retrieved is not None
        assert retrieved.content.raw_text == memory.content.raw_text
    
    def test_similarity_search(self, storage):
        """Test vector search with pgvector"""
        memories = [create_test_memory(f"Memory {i}", embedding_dim=128) for i in range(10)]
        for m in memories:
            storage.save_working(m)
        
        # Search
        results = storage.similarity_search(
            memories[0].content.embedding,
            k=5,
        )
        
        assert len(results) == 5
        assert results[0][0].id == memories[0].id


# Integration test that works with either backend
class TestStorageIntegration:
    """Integration tests that work with any storage backend"""
    
    @pytest.fixture(params=["sqlite::memory:"])
    def storage(self, request):
        """Parametrized fixture for different backends"""
        s = create_storage(request.param, embedding_dim=64)
        yield s
        s.close()
    
    def test_full_workflow(self, storage):
        """Test complete memory workflow"""
        # 1. Create memories during "conversation"
        memories = []
        for i in range(5):
            m = create_test_memory(f"Exchange {i}", embedding_dim=64)
            storage.save_working(m)
            memories.append(m)
        
        # 2. Create temporal associations
        for i in range(len(memories) - 1):
            storage.save_association(Association.create(
                source_id=memories[i].id,
                target_id=memories[i + 1].id,
                association_type=AssociationType.TEMPORAL,
            ))
        
        # 3. Recall (similarity search)
        results = storage.similarity_search(
            memories[2].content.embedding,
            k=3,
        )
        assert len(results) >= 1
        
        # 4. Get associated memories
        associated = storage.get_associated_memories(memories[2].id)
        assert len(associated) >= 1  # At least one neighbor
        
        # 5. Consolidation
        for m in memories[:3]:
            storage.promote_to_longterm(m.id, ConsolidationLevel.FULL)
        
        # 6. Check working vs consolidated
        working = storage.get_working_memory()
        assert len(working) == 2  # Last 2 not consolidated
        
        stats = storage.get_stats()
        assert stats["consolidated_memories"] == 3
        assert stats["working_memories"] == 2
        
        # 7. Decay
        config = DecayConfig(memory_half_life_days=30)
        storage.apply_decay(config)
        
        # 8. Cleanup
        storage.cleanup_weak(min_strength=0.5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
