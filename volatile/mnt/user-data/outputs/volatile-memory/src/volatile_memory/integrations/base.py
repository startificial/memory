"""
Base Middleware Interface

Provides a consistent interface for integrating volatile memory
with various LLM frameworks. The middleware pattern allows:
1. Automatic memory retrieval before response generation
2. Automatic memory encoding after interactions
3. Personality-aware response modification
4. Consolidation scheduling
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, TypeVar
from uuid import UUID

from ..core.types import (
    MemoryUnit,
    Interaction,
    RecallContext,
    EmotionalGist,
    Granularity,
    utcnow,
)
from ..storage.base import MemoryStorage
from ..engines.encoding import EncodingEngine, EncodingConfig
from ..engines.contamination import ContaminationEngine, ContaminationConfig, ContaminationContext
from ..engines.consolidation import ConsolidationEngine, ConsolidationConfig
from ..personality.core import PersonalitySystem
from ..personality.dynamics import PersonalityDynamics
from ..llm.base import LLMBackend, EmbeddingBackend


T = TypeVar("T")


@dataclass
class MiddlewareConfig:
    """Configuration for memory middleware"""
    
    # Retrieval settings
    retrieve_on_message: bool = True
    max_memories_to_retrieve: int = 5
    similarity_threshold: float = 0.5
    include_associations: bool = True
    association_hops: int = 1
    
    # Encoding settings
    encode_after_response: bool = True
    encoding_granularity: Granularity = Granularity.EXCHANGE
    
    # Contamination settings
    contaminate_on_recall: bool = True
    
    # Consolidation settings
    auto_consolidate: bool = True
    consolidation_check_interval: int = 10  # Every N interactions
    
    # Personality settings
    use_personality: bool = True
    update_personality_on_consolidation: bool = True
    
    # Context injection
    inject_memories_as_context: bool = True
    memory_context_template: str = """
Relevant memories from past interactions:
{memories}

Current personality state: {personality}
"""
    
    # Callbacks
    on_memory_retrieved: Callable[[list[MemoryUnit]], None] | None = None
    on_memory_encoded: Callable[[MemoryUnit], None] | None = None
    on_consolidation: Callable[[dict], None] | None = None


@dataclass
class RetrievalResult:
    """Result of memory retrieval"""
    memories: list[MemoryUnit]
    associations: list[tuple[UUID, UUID, str]] = field(default_factory=list)
    contamination_applied: bool = False
    retrieval_time_ms: float = 0.0
    
    def format_for_context(self, max_length: int = 2000) -> str:
        """Format memories as context string"""
        if not self.memories:
            return "No relevant past memories."
        
        parts = []
        total_length = 0
        
        for memory in self.memories:
            # Prefer summary, fall back to gist
            content = memory.content.summary or memory.content.emotional_gist.essence
            
            if total_length + len(content) > max_length:
                break
            
            parts.append(f"- {content}")
            total_length += len(content)
        
        return "\n".join(parts)


class MemoryMiddleware(ABC):
    """
    Abstract base class for framework-specific memory middleware.
    
    Provides common functionality for:
    - Memory retrieval and injection
    - Interaction encoding
    - Personality integration
    - Consolidation scheduling
    """
    
    def __init__(
        self,
        storage: MemoryStorage,
        llm: LLMBackend,
        embedder: EmbeddingBackend,
        config: MiddlewareConfig | None = None,
        personality: PersonalitySystem | None = None,
    ):
        self.storage = storage
        self.llm = llm
        self.embedder = embedder
        self.config = config or MiddlewareConfig()
        
        # Initialize engines
        self.encoding_engine = EncodingEngine(
            llm=llm,
            embedder=embedder,
            config=EncodingConfig(
                initial_strength=1.0,
                detect_contextual_associations=True,
            ),
        )
        
        self.contamination_engine = ContaminationEngine(
            llm=llm,
            config=ContaminationConfig(
                base_intensity=0.1,
                temperature=0.7,
            ),
        )
        
        self.consolidation_engine = ConsolidationEngine(
            storage=storage,
            config=ConsolidationConfig(),
        )
        
        # Personality
        self.personality = personality or PersonalitySystem()
        self.personality_dynamics = PersonalityDynamics(self.personality)
        
        # Tracking
        self._interaction_count = 0
        self._last_retrieval: RetrievalResult | None = None
    
    def retrieve_memories(
        self,
        query: str,
        context: RecallContext | None = None,
    ) -> RetrievalResult:
        """
        Retrieve relevant memories for a query.
        
        Args:
            query: The query/message to retrieve memories for
            context: Optional recall context
            
        Returns:
            RetrievalResult with memories and metadata
        """
        import time
        start_time = time.time()
        
        # Generate query embedding
        query_embedding = self.embedder.embed(query)
        
        # Search for similar memories
        memories = self.storage.similarity_search(
            embedding=query_embedding,
            limit=self.config.max_memories_to_retrieve,
            threshold=self.config.similarity_threshold,
        )
        
        # Get associations if configured
        associations = []
        if self.config.include_associations and memories:
            for memory in memories[:3]:  # Limit association lookup
                assocs = self.storage.get_associated_memories(
                    memory.id,
                    max_hops=self.config.association_hops,
                    min_strength=0.3,
                )
                for assoc_memory in assocs:
                    if assoc_memory.id not in [m.id for m in memories]:
                        associations.append((memory.id, assoc_memory.id, "associated"))
                        memories.append(assoc_memory)
        
        # Apply contamination if configured
        contamination_applied = False
        if self.config.contaminate_on_recall:
            contamination_context = ContaminationContext(
                recall_trigger=query,
                current_emotion=context.current_emotional_state if context else None,
            )
            
            for i, memory in enumerate(memories):
                contaminated, report = self.contamination_engine.contaminate(
                    memory,
                    contamination_context,
                )
                memories[i] = contaminated
                
                if report.is_significant():
                    contamination_applied = True
                    # Save contaminated memory
                    self.storage.update(contaminated)
        
        retrieval_time = (time.time() - start_time) * 1000
        
        result = RetrievalResult(
            memories=memories,
            associations=associations,
            contamination_applied=contamination_applied,
            retrieval_time_ms=retrieval_time,
        )
        
        self._last_retrieval = result
        
        # Callback
        if self.config.on_memory_retrieved:
            self.config.on_memory_retrieved(memories)
        
        return result
    
    def encode_interaction(
        self,
        user_message: str,
        assistant_response: str,
        timestamp: datetime | None = None,
        metadata: dict | None = None,
    ) -> MemoryUnit:
        """
        Encode an interaction as a memory.
        
        Args:
            user_message: The user's message
            assistant_response: The assistant's response
            timestamp: Optional timestamp (defaults to now)
            metadata: Optional metadata
            
        Returns:
            The encoded MemoryUnit
        """
        interaction = Interaction(
            user_message=user_message,
            assistant_response=assistant_response,
            timestamp=timestamp or utcnow(),
            metadata=metadata or {},
        )
        
        # Encode
        result = self.encoding_engine.encode(
            interaction,
            granularity=self.config.encoding_granularity,
        )
        
        # Save memory
        self.storage.save_working(result.memory)
        
        # Save associations
        for assoc in result.associations:
            self.storage.save_association(assoc)
        
        # Update personality from experience
        if self.config.use_personality:
            self.personality_dynamics.process_experience(
                result.memory.content.emotional_gist,
                intensity=0.5,
            )
        
        # Callback
        if self.config.on_memory_encoded:
            self.config.on_memory_encoded(result.memory)
        
        # Check consolidation
        self._interaction_count += 1
        if (
            self.config.auto_consolidate and
            self._interaction_count % self.config.consolidation_check_interval == 0
        ):
            self._maybe_consolidate()
        
        return result.memory
    
    def _maybe_consolidate(self) -> None:
        """Run consolidation if needed"""
        if not self.consolidation_engine.should_consolidate():
            return
        
        # Run consolidation
        report = self.consolidation_engine.run_consolidation()
        
        # Update personality from consolidated memories
        if self.config.update_personality_on_consolidation and report.consolidated:
            consolidated_ids = [cid for cid, _ in report.consolidated]
            memories = [self.storage.get(cid) for cid in consolidated_ids]
            memories = [m for m in memories if m]  # Filter None
            
            changes = self.personality.update_from_memories(memories)
            report.personality_updates = changes
        
        # Callback
        if self.config.on_consolidation:
            self.config.on_consolidation(report.__dict__)
    
    def get_context_injection(self, query: str) -> str:
        """
        Get the context string to inject before the LLM prompt.
        
        This combines retrieved memories and personality state.
        """
        if not self.config.inject_memories_as_context:
            return ""
        
        # Retrieve memories
        result = self.retrieve_memories(query)
        
        # Format memories
        memory_text = result.format_for_context()
        
        # Get personality description
        personality_text = ""
        if self.config.use_personality:
            snapshot = self.personality.get_snapshot()
            personality_text = snapshot.dominant_affect
            if snapshot.behavioral_tendencies:
                personality_text += f" ({', '.join(snapshot.behavioral_tendencies)})"
        
        # Format template
        context = self.config.memory_context_template.format(
            memories=memory_text,
            personality=personality_text or "balanced",
        )
        
        return context.strip()
    
    def get_response_modifiers(self) -> dict[str, Any]:
        """Get personality-based response modifiers"""
        if not self.config.use_personality:
            return {}
        
        return self.personality.get_response_modifiers()
    
    @abstractmethod
    def wrap_chain(self, chain: T) -> T:
        """
        Wrap a framework chain with memory middleware.
        
        This is framework-specific and must be implemented by subclasses.
        """
        pass
    
    @abstractmethod
    def create_memory_chain(self, base_llm: Any) -> Any:
        """
        Create a new chain with memory integration.
        
        This is framework-specific and must be implemented by subclasses.
        """
        pass
    
    def force_consolidation(self) -> dict:
        """Force a consolidation run"""
        report = self.consolidation_engine.run_consolidation(force=True)
        return report.__dict__
    
    def get_stats(self) -> dict:
        """Get middleware statistics"""
        storage_stats = self.storage.get_stats()
        
        return {
            "storage": storage_stats,
            "interactions_processed": self._interaction_count,
            "personality_state": self.personality.get_snapshot().to_dict(),
            "last_retrieval": {
                "memories_found": len(self._last_retrieval.memories) if self._last_retrieval else 0,
                "contamination_applied": self._last_retrieval.contamination_applied if self._last_retrieval else False,
            } if self._last_retrieval else None,
        }
