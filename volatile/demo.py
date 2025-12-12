#!/usr/bin/env python3
"""
Demo: Volatile Memory Storage Backend

This demonstrates the core storage functionality:
1. Creating and storing memories
2. Vector similarity search
3. Building association graphs
4. Memory decay over time
5. Consolidation from working to long-term memory
"""

import numpy as np
from datetime import datetime, timedelta, timezone

from volatile_memory import (
    create_storage,
    DecayConfig,
    MemoryUnit,
    MemoryContent,
    EmotionalGist,
    Association,
    AssociationType,
    Granularity,
    ConsolidationLevel,
)


def create_embedding(text: str, dim: int = 128) -> list[float]:
    """
    Simulate embedding generation.
    In production, use a real embedding model (OpenAI, Sentence Transformers, etc.)
    """
    # Use hash of text to create deterministic "embeddings" for demo
    np.random.seed(hash(text) % 2**32)
    vec = np.random.randn(dim)
    return list(vec / np.linalg.norm(vec))


def create_memory(
    text: str,
    summary: str,
    affect: str,
    valence: float,
    arousal: float,
    tags: list[str],
) -> MemoryUnit:
    """Create a memory with the given content"""
    return MemoryUnit.create(
        content=MemoryContent(
            raw_text=text,
            summary=summary,
            emotional_gist=EmotionalGist(
                primary_affect=affect,
                valence=valence,
                arousal=arousal,
                salience_tags=tags,
                essence=summary,
                actors=["user"],
                topic_anchors=tags[:2] if tags else [],
            ),
            embedding=create_embedding(text),
            gist_embedding=create_embedding(summary),
        ),
        granularity=Granularity.EXCHANGE,
    )


def main():
    print("=" * 60)
    print("VOLATILE MEMORY DEMO")
    print("=" * 60)
    
    # Create in-memory SQLite storage
    print("\n1. Creating storage backend...")
    storage = create_storage("sqlite::memory:", embedding_dim=128)
    print("   ✓ SQLite storage initialized")
    
    # Create some memories from a simulated conversation
    print("\n2. Encoding memories from conversation...")
    
    memories = [
        create_memory(
            text="User shared they just got a promotion at work",
            summary="User got promoted",
            affect="joy",
            valence=0.9,
            arousal=0.8,
            tags=["career", "achievement", "celebration"],
        ),
        create_memory(
            text="User mentioned feeling stressed about new responsibilities",
            summary="User stressed about new role",
            affect="anxiety",
            valence=-0.3,
            arousal=0.7,
            tags=["career", "stress", "responsibility"],
        ),
        create_memory(
            text="User asked about meditation techniques for stress",
            summary="User interested in meditation",
            affect="curiosity",
            valence=0.2,
            arousal=0.4,
            tags=["wellness", "stress", "meditation"],
        ),
        create_memory(
            text="We discussed a 5-minute breathing exercise",
            summary="Discussed breathing techniques",
            affect="calm",
            valence=0.5,
            arousal=0.2,
            tags=["wellness", "meditation", "practical"],
        ),
        create_memory(
            text="User said they'll try it tomorrow morning",
            summary="User committed to trying meditation",
            affect="hope",
            valence=0.6,
            arousal=0.3,
            tags=["commitment", "wellness", "future"],
        ),
    ]
    
    # Save to working memory
    for i, mem in enumerate(memories):
        storage.save_working(mem)
        print(f"   ✓ Memory {i+1}: {mem.content.summary}")
    
    # Create temporal associations (conversation flow)
    print("\n3. Creating temporal associations...")
    for i in range(len(memories) - 1):
        assoc = Association.create(
            source_id=memories[i].id,
            target_id=memories[i + 1].id,
            association_type=AssociationType.TEMPORAL,
            strength=0.9,
        )
        storage.save_association(assoc)
    
    # Create contextual associations (related topics)
    print("   Creating contextual associations...")
    # Career memories
    storage.save_association(Association.create(
        source_id=memories[0].id,  # promotion
        target_id=memories[1].id,  # stress about responsibilities
        association_type=AssociationType.CONTEXTUAL,
        strength=0.8,
    ))
    # Wellness cluster
    storage.save_association(Association.create(
        source_id=memories[2].id,  # meditation interest
        target_id=memories[3].id,  # breathing exercise
        association_type=AssociationType.CONTEXTUAL,
        strength=0.85,
    ))
    print("   ✓ Association graph created")
    
    # Demonstrate similarity search
    print("\n4. Vector similarity search...")
    query = "User feeling overwhelmed at work"
    query_embedding = create_embedding(query)
    
    results = storage.similarity_search(
        embedding=query_embedding,
        k=3,
        index="content",
    )
    
    print(f"   Query: '{query}'")
    print("   Top matches:")
    for mem, score in results:
        print(f"     - {mem.content.summary} (similarity: {score:.3f})")
    
    # Demonstrate association traversal
    print("\n5. Association graph traversal...")
    stress_memory = memories[1]  # "User stressed about new role"
    
    print(f"   Starting from: '{stress_memory.content.summary}'")
    associated = storage.get_associated_memories(stress_memory.id, max_hops=2)
    print("   Associated memories:")
    for mem, strength, hops in associated:
        print(f"     - {mem.content.summary} (strength: {strength:.2f}, hops: {hops})")
    
    # Show statistics
    print("\n6. Storage statistics...")
    stats = storage.get_stats()
    print(f"   Total memories: {stats['total_memories']}")
    print(f"   Working memory: {stats['working_memories']}")
    print(f"   Consolidated: {stats['consolidated_memories']}")
    print(f"   Associations: {stats['total_associations']}")
    print(f"   Avg strength: {stats['avg_memory_strength']:.3f}")
    
    # Demonstrate consolidation
    print("\n7. Consolidating to long-term memory...")
    for i, mem in enumerate(memories[:3]):
        storage.promote_to_longterm(mem.id, ConsolidationLevel.FULL)
    for i, mem in enumerate(memories[3:]):
        storage.promote_to_longterm(mem.id, ConsolidationLevel.PARTIAL)
    
    stats = storage.get_stats()
    print(f"   ✓ Consolidated: {stats['consolidated_memories']} memories")
    print(f"   ✓ Working memory: {stats['working_memories']} memories")
    
    # Demonstrate decay
    print("\n8. Simulating memory decay (30 days)...")
    
    # Get a memory's strength before decay
    mem = storage.get(memories[0].id)
    print(f"   Memory strength before: {mem.strength:.3f}")
    
    # Apply decay as if 30 days passed
    future_time = datetime.now(timezone.utc) + timedelta(days=30)
    config = DecayConfig(memory_half_life_days=30)
    memories_decayed, assocs_decayed = storage.apply_decay(config, reference_time=future_time)
    
    # Check strength after
    mem = storage.get(memories[0].id)
    print(f"   Memory strength after:  {mem.strength:.3f}")
    print(f"   ✓ {memories_decayed} memories decayed")
    print(f"   ✓ {assocs_decayed} associations decayed")
    
    # Cleanup
    print("\n9. Cleaning up weak memories...")
    deleted_mem, deleted_assoc = storage.cleanup_weak(min_strength=0.4)
    print(f"   ✓ Deleted {deleted_mem} weak memories")
    print(f"   ✓ Deleted {deleted_assoc} weak associations")
    
    final_stats = storage.get_stats()
    print(f"\n   Final state: {final_stats['total_memories']} memories, "
          f"{final_stats['total_associations']} associations")
    
    storage.close()
    
    print("\n" + "=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)
    print("\nKey concepts demonstrated:")
    print("  • Memory encoding with emotional gist")
    print("  • Vector similarity search")
    print("  • Association graph building and traversal")
    print("  • Working → long-term consolidation")
    print("  • Time-based strength decay")
    print("  • Cleanup of weak memories")


if __name__ == "__main__":
    main()
