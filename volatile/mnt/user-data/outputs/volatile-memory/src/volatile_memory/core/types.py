"""Core types and data structures for volatile memory"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import UUID, uuid4


def utcnow() -> datetime:
    """Get current UTC time as timezone-aware datetime"""
    return datetime.now(timezone.utc)


class Granularity(str, Enum):
    """Memory granularity levels"""
    CONVERSATION = "conversation"
    EXCHANGE = "exchange"
    SEMANTIC_UNIT = "semantic_unit"


class ConsolidationLevel(str, Enum):
    """How much detail survives consolidation"""
    FULL = "full"              # Raw text preserved
    PARTIAL = "partial"        # Fragments + summary
    GIST_ONLY = "gist_only"   # Only emotional essence


class AssociationType(str, Enum):
    """Types of associations between memories"""
    TEMPORAL = "temporal"           # Sequential in time
    CAUSAL = "causal"              # One led to another
    CONTEXTUAL = "contextual"      # Shared context/topic
    RECALL_TRIGGERED = "recall"    # Remembered together


@dataclass
class EmotionalGist:
    """
    The irreducible emotional core that survives fragmentation.
    This is what remains when all details are forgotten.
    """
    primary_affect: str              # "warmth", "tension", "curiosity", etc.
    valence: float                   # -1 (negative) to 1 (positive)
    arousal: float                   # 0 (calm) to 1 (intense)
    salience_tags: list[str]         # ["felt_understood", "conflict", "discovery"]
    essence: str                     # 1-2 sentence emotional summary
    actors: list[str]                # Who was involved
    topic_anchors: list[str]         # Key themes
    
    def to_dict(self) -> dict:
        return {
            "primary_affect": self.primary_affect,
            "valence": self.valence,
            "arousal": self.arousal,
            "salience_tags": self.salience_tags,
            "essence": self.essence,
            "actors": self.actors,
            "topic_anchors": self.topic_anchors,
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "EmotionalGist":
        return cls(**data)


@dataclass
class MemoryContent:
    """Content at multiple levels of abstraction"""
    raw_text: str | None             # Full detail (erodes first)
    summary: str | None              # Compressed (erodes second)
    emotional_gist: EmotionalGist    # Core feeling (most durable)
    embedding: list[float]           # For retrieval
    gist_embedding: list[float]      # Emotional similarity search
    
    def to_dict(self) -> dict:
        return {
            "raw_text": self.raw_text,
            "summary": self.summary,
            "emotional_gist": self.emotional_gist.to_dict(),
            "embedding": self.embedding,
            "gist_embedding": self.gist_embedding,
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "MemoryContent":
        return cls(
            raw_text=data.get("raw_text"),
            summary=data.get("summary"),
            emotional_gist=EmotionalGist.from_dict(data["emotional_gist"]),
            embedding=data["embedding"],
            gist_embedding=data["gist_embedding"],
        )


@dataclass
class RecallEvent:
    """Record of a memory being recalled"""
    timestamp: datetime
    trigger_context: str
    contamination_intensity: float
    changes: list[dict]


@dataclass
class MemoryUnit:
    """A single memory at any granularity"""
    id: UUID
    granularity: Granularity
    content: MemoryContent
    
    # Hierarchy
    parent_id: UUID | None = None
    children_ids: list[UUID] = field(default_factory=list)
    
    # Temporal
    created_at: datetime = field(default_factory=utcnow)
    last_recalled: datetime | None = None
    
    # Consolidation state
    is_consolidated: bool = False
    consolidation_level: ConsolidationLevel = ConsolidationLevel.FULL
    
    # Strength and decay
    strength: float = 1.0
    recall_count: int = 0
    
    # Recall history
    recall_history: list[RecallEvent] = field(default_factory=list)
    
    # Metadata
    metadata: dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def create(
        cls,
        content: MemoryContent,
        granularity: Granularity = Granularity.EXCHANGE,
        **kwargs
    ) -> "MemoryUnit":
        return cls(
            id=uuid4(),
            granularity=granularity,
            content=content,
            **kwargs
        )


@dataclass
class Association:
    """Connection between two memories"""
    id: UUID
    source_id: UUID
    target_id: UUID
    association_type: AssociationType
    strength: float = 1.0
    created_at: datetime = field(default_factory=utcnow)
    last_activated: datetime = field(default_factory=utcnow)
    activation_count: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def create(
        cls,
        source_id: UUID,
        target_id: UUID,
        association_type: AssociationType,
        **kwargs
    ) -> "Association":
        return cls(
            id=uuid4(),
            source_id=source_id,
            target_id=target_id,
            association_type=association_type,
            **kwargs
        )


@dataclass
class Interaction:
    """A single interaction to be encoded as memory"""
    user_message: str
    assistant_response: str
    timestamp: datetime = field(default_factory=utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)
    
    # Optional pre-computed values
    sentiment_valence: float | None = None
    sentiment_arousal: float | None = None
    topics: list[str] | None = None


@dataclass
class RecallContext:
    """Context for memory retrieval"""
    query: str
    current_emotional_state: EmotionalGist | None = None
    environmental_details: str | None = None
    current_topics: list[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=utcnow)
    
    @classmethod
    def from_query(cls, query: str) -> "RecallContext":
        return cls(query=query)
    
    @classmethod
    def from_message(cls, message: str) -> "RecallContext":
        return cls(query=message)


@dataclass
class ContaminationReport:
    """Report of changes made during recall"""
    memory_id: UUID
    intensity: float
    contamination_type: str  # "normal" | "spike"
    changes: list[dict]
    
    def is_significant(self) -> bool:
        return self.intensity > 0.3 or len(self.changes) > 2


@dataclass
class ConsolidationReport:
    """Report from consolidation process"""
    timestamp: datetime = field(default_factory=utcnow)
    consolidated: list[tuple[UUID, ConsolidationLevel]] = field(default_factory=list)
    discarded: list[UUID] = field(default_factory=list)
    personality_updates: dict[str, float] = field(default_factory=dict)
    associations_decayed: int = 0
    memories_decayed: int = 0
