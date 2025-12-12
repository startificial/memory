"""Abstract storage backend interface"""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Iterator
from uuid import UUID

from ..core.types import (
    MemoryUnit,
    Association,
    AssociationType,
    ConsolidationLevel,
)


class DecayConfig:
    """Configuration for decay operations"""
    def __init__(
        self,
        memory_half_life_days: float = 30,
        association_half_life_days: float = 14,
        min_strength: float = 0.01,  # Below this, eligible for cleanup
    ):
        self.memory_half_life_days = memory_half_life_days
        self.association_half_life_days = association_half_life_days
        self.min_strength = min_strength


class StorageBackend(ABC):
    """
    Abstract interface for memory storage.
    
    Implementations must support:
    - Vector similarity search (content and gist embeddings)
    - Association graph storage and traversal
    - Working vs consolidated memory distinction
    - Time-based decay operations
    - Atomic updates for contamination
    
    The storage separates "working memory" (recent, not yet consolidated)
    from "long-term memory" (consolidated, subject to decay).
    """
    
    # ==================== Memory Operations ====================
    
    @abstractmethod
    def save(self, memory: MemoryUnit) -> None:
        """
        Save memory to long-term storage.
        Memory should have is_consolidated=True.
        """
        ...
    
    @abstractmethod
    def save_working(self, memory: MemoryUnit) -> None:
        """
        Save memory to working memory buffer.
        Memory should have is_consolidated=False.
        """
        ...
    
    @abstractmethod
    def get(self, memory_id: UUID) -> MemoryUnit | None:
        """Get a specific memory by ID"""
        ...
    
    @abstractmethod
    def update(self, memory: MemoryUnit) -> None:
        """
        Update an existing memory.
        Used after contamination modifies a memory during recall.
        """
        ...
    
    @abstractmethod
    def delete(self, memory_id: UUID) -> None:
        """Delete a memory and its associations"""
        ...
    
    @abstractmethod
    def get_working_memory(self) -> list[MemoryUnit]:
        """Get all memories in working memory (not yet consolidated)"""
        ...
    
    @abstractmethod
    def clear_working_memory(self) -> None:
        """Clear working memory after consolidation"""
        ...
    
    @abstractmethod
    def promote_to_longterm(self, memory_id: UUID, level: ConsolidationLevel) -> None:
        """Move memory from working to long-term with given consolidation level"""
        ...
    
    # ==================== Search Operations ====================
    
    @abstractmethod
    def similarity_search(
        self,
        embedding: list[float],
        k: int = 10,
        index: str = "content",  # "content" or "gist"
        min_strength: float = 0.0,
        include_working: bool = True,
        filters: dict | None = None,
    ) -> list[tuple[MemoryUnit, float]]:
        """
        Vector similarity search.
        
        Args:
            embedding: Query vector
            k: Number of results
            index: Which embedding to search ("content" or "gist")
            min_strength: Filter by minimum strength
            include_working: Include working memory in search
            filters: Additional metadata filters
            
        Returns:
            List of (memory, similarity_score) tuples, sorted by similarity
        """
        ...
    
    @abstractmethod
    def get_recent(
        self,
        n: int = 10,
        include_working: bool = True,
        since: datetime | None = None,
    ) -> list[MemoryUnit]:
        """Get most recent memories"""
        ...
    
    # ==================== Association Operations ====================
    
    @abstractmethod
    def save_association(self, association: Association) -> None:
        """Save an association between memories"""
        ...
    
    @abstractmethod
    def get_associations(
        self,
        memory_id: UUID,
        direction: str = "both",  # "outgoing", "incoming", "both"
        association_types: list[AssociationType] | None = None,
        min_strength: float = 0.0,
    ) -> list[Association]:
        """Get associations for a memory"""
        ...
    
    @abstractmethod
    def get_associated_memories(
        self,
        memory_id: UUID,
        max_hops: int = 1,
        min_strength: float = 0.1,
    ) -> list[tuple[MemoryUnit, float, int]]:
        """
        Get memories associated with given memory.
        
        Returns:
            List of (memory, combined_strength, hop_count) tuples
        """
        ...
    
    @abstractmethod
    def update_association(self, association: Association) -> None:
        """Update an existing association"""
        ...
    
    @abstractmethod
    def activate_association(self, association_id: UUID) -> None:
        """
        Record that an association was activated (used).
        Increments activation_count and updates last_activated.
        """
        ...
    
    # ==================== Decay Operations ====================
    
    @abstractmethod
    def apply_decay(self, config: DecayConfig, reference_time: datetime | None = None) -> tuple[int, int]:
        """
        Apply time-based decay to memories and associations.
        
        Args:
            config: Decay configuration
            reference_time: Time to calculate decay from (default: now)
            
        Returns:
            Tuple of (memories_affected, associations_affected)
        """
        ...
    
    @abstractmethod
    def cleanup_weak(self, min_strength: float = 0.01) -> tuple[int, int]:
        """
        Remove memories and associations below strength threshold.
        
        Returns:
            Tuple of (memories_deleted, associations_deleted)
        """
        ...
    
    # ==================== Iteration ====================
    
    def iter_memories(
        self,
        min_strength: float = 0.0,
        consolidated_only: bool = False,
        batch_size: int = 100,
    ) -> Iterator[MemoryUnit]:
        """
        Iterate over all memories.
        Default implementation uses get_recent with pagination.
        Override for more efficient implementations.
        """
        # Default implementation - backends should override
        offset = 0
        while True:
            # This is inefficient - backends should override
            memories = self.get_recent(n=batch_size, include_working=not consolidated_only)
            if not memories:
                break
            for m in memories:
                if m.strength >= min_strength:
                    yield m
            if len(memories) < batch_size:
                break
            offset += batch_size
    
    # ==================== Stats ====================
    
    @abstractmethod
    def get_stats(self) -> dict:
        """
        Get storage statistics.
        
        Returns dict with keys:
        - total_memories
        - working_memories
        - consolidated_memories
        - total_associations
        - avg_memory_strength
        - avg_association_strength
        """
        ...
    
    # ==================== Lifecycle ====================
    
    @abstractmethod
    def initialize(self) -> None:
        """Initialize storage (create tables, indexes, etc.)"""
        ...
    
    @abstractmethod
    def close(self) -> None:
        """Close connections and cleanup"""
        ...
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
