"""
Encoding Engine - Transforms interactions into memory units

The encoding engine is responsible for:
1. Extracting emotional gists from interactions
2. Generating summaries at multiple levels
3. Creating embeddings for retrieval
4. Producing properly structured MemoryUnits
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable
from uuid import UUID, uuid4

from ..core.types import (
    MemoryUnit,
    MemoryContent,
    EmotionalGist,
    Granularity,
    Interaction,
    AssociationType,
    Association,
    utcnow,
)
from ..llm.base import LLMBackend, EmbeddingBackend


@dataclass
class EncodingConfig:
    """Configuration for the encoding engine"""
    
    # Granularity settings
    auto_chunk: bool = True
    chunk_max_tokens: int = 500
    
    # Embedding settings  
    embed_raw_text: bool = True
    embed_gist: bool = True
    
    # Summary settings
    summary_max_length: int = 100
    preserve_emotion_in_summary: bool = True
    
    # Gist extraction
    gist_temperature: float = 0.3
    
    # Association detection
    detect_temporal_associations: bool = True
    detect_contextual_associations: bool = True
    topic_similarity_threshold: float = 0.5
    
    # Initial memory strength
    initial_strength: float = 1.0
    
    # Emotional boost - high arousal memories start stronger
    arousal_strength_boost: float = 0.2


@dataclass
class EncodingResult:
    """Result of encoding an interaction"""
    memory: MemoryUnit
    associations: list[Association] = field(default_factory=list)
    processing_time_ms: float = 0.0
    tokens_used: int = 0


class EncodingEngine:
    """
    Transforms raw interactions into structured memory units.
    
    The encoding process mirrors how humans encode experiences:
    1. Extract the emotional significance (what it felt like)
    2. Compress to manageable summary (what happened)
    3. Create retrieval cues (embeddings)
    4. Link to related memories (associations)
    """
    
    def __init__(
        self,
        llm: LLMBackend,
        embedder: EmbeddingBackend,
        config: EncodingConfig | None = None,
    ):
        self.llm = llm
        self.embedder = embedder
        self.config = config or EncodingConfig()
        
        # Track recent memories for association detection
        self._recent_memories: list[tuple[UUID, list[str], datetime]] = []
        self._max_recent = 20
    
    def encode(
        self,
        interaction: Interaction,
        granularity: Granularity = Granularity.EXCHANGE,
        parent_id: UUID | None = None,
        context: str | None = None,
    ) -> EncodingResult:
        """
        Encode an interaction into a memory unit.
        
        Args:
            interaction: The user-assistant interaction to encode
            granularity: Memory granularity level
            parent_id: Optional parent memory ID for hierarchy
            context: Additional context for gist extraction
            
        Returns:
            EncodingResult with memory and detected associations
        """
        import time
        start_time = time.time()
        tokens_used = 0
        
        # 1. Combine interaction into full text
        full_text = self._format_interaction(interaction)
        
        # 2. Extract emotional gist
        gist_data = self.llm.extract_gist(full_text, context=context, temperature=self.config.gist_temperature)
        emotional_gist = EmotionalGist(
            primary_affect=gist_data.get("primary_affect", "neutral"),
            valence=float(gist_data.get("valence", 0.0)),
            arousal=float(gist_data.get("arousal", 0.5)),
            salience_tags=gist_data.get("salience_tags", []),
            essence=gist_data.get("essence", ""),
            actors=gist_data.get("actors", ["user", "assistant"]),
            topic_anchors=gist_data.get("topic_anchors", []),
        )
        
        # 3. Generate summary
        summary = self.llm.generate_summary(
            full_text,
            max_length=self.config.summary_max_length,
            preserve_emotion=self.config.preserve_emotion_in_summary,
        )
        
        # 4. Generate embeddings
        content_embedding = self.embedder.embed(full_text) if self.config.embed_raw_text else []
        gist_embedding = self.embedder.embed(emotional_gist.essence) if self.config.embed_gist else []
        
        # 5. Create memory content
        content = MemoryContent(
            raw_text=full_text,
            summary=summary,
            emotional_gist=emotional_gist,
            embedding=content_embedding,
            gist_embedding=gist_embedding,
        )
        
        # 6. Calculate initial strength (boost for high arousal)
        strength = self.config.initial_strength
        if emotional_gist.arousal > 0.7:
            strength += self.config.arousal_strength_boost * emotional_gist.arousal
        strength = min(strength, 1.5)  # Cap at 1.5
        
        # 7. Create memory unit
        memory = MemoryUnit(
            id=uuid4(),
            granularity=granularity,
            content=content,
            parent_id=parent_id,
            created_at=interaction.timestamp,
            strength=strength,
            metadata={
                "original_timestamp": interaction.timestamp.isoformat(),
                "encoding_version": "1.0",
                **(interaction.metadata or {}),
            }
        )
        
        # 8. Detect associations
        associations = self._detect_associations(memory, emotional_gist.topic_anchors)
        
        # 9. Update recent memories
        self._update_recent(memory.id, emotional_gist.topic_anchors)
        
        processing_time = (time.time() - start_time) * 1000
        
        return EncodingResult(
            memory=memory,
            associations=associations,
            processing_time_ms=processing_time,
            tokens_used=tokens_used,
        )
    
    def encode_batch(
        self,
        interactions: list[Interaction],
        granularity: Granularity = Granularity.EXCHANGE,
        conversation_id: UUID | None = None,
    ) -> list[EncodingResult]:
        """
        Encode multiple interactions, detecting temporal associations.
        
        Args:
            interactions: List of interactions in chronological order
            granularity: Memory granularity for all memories
            conversation_id: Optional conversation-level parent ID
            
        Returns:
            List of EncodingResults with temporal chain associations
        """
        results = []
        previous_memory_id: UUID | None = None
        
        for i, interaction in enumerate(interactions):
            # Build context from conversation so far
            context = None
            if i > 0 and results:
                recent_summaries = [r.memory.content.summary for r in results[-3:]]
                context = "Previous in conversation: " + " | ".join(filter(None, recent_summaries))
            
            result = self.encode(
                interaction,
                granularity=granularity,
                parent_id=conversation_id,
                context=context,
            )
            
            # Add temporal association to previous memory
            if previous_memory_id and self.config.detect_temporal_associations:
                temporal_assoc = Association.create(
                    source_id=previous_memory_id,
                    target_id=result.memory.id,
                    association_type=AssociationType.TEMPORAL,
                    strength=0.9,  # Strong temporal link
                    metadata={"sequence_position": i}
                )
                result.associations.append(temporal_assoc)
            
            results.append(result)
            previous_memory_id = result.memory.id
        
        return results
    
    def encode_text(
        self,
        text: str,
        granularity: Granularity = Granularity.SEMANTIC_UNIT,
        timestamp: datetime | None = None,
        metadata: dict | None = None,
    ) -> EncodingResult:
        """
        Encode arbitrary text (not an interaction) as a memory.
        
        Useful for encoding notes, observations, or imported content.
        """
        # Create a pseudo-interaction
        interaction = Interaction(
            user_message=text,
            assistant_response="",
            timestamp=timestamp or utcnow(),
            metadata=metadata or {},
        )
        
        return self.encode(interaction, granularity=granularity)
    
    def _format_interaction(self, interaction: Interaction) -> str:
        """Format interaction as text for processing"""
        parts = []
        
        if interaction.user_message:
            parts.append(f"User: {interaction.user_message}")
        
        if interaction.assistant_response:
            parts.append(f"Assistant: {interaction.assistant_response}")
        
        return "\n\n".join(parts)
    
    def _detect_associations(
        self,
        memory: MemoryUnit,
        topics: list[str],
    ) -> list[Association]:
        """Detect contextual associations with recent memories"""
        associations = []
        
        if not self.config.detect_contextual_associations:
            return associations
        
        topic_set = set(t.lower() for t in topics)
        
        for recent_id, recent_topics, _ in self._recent_memories:
            # Skip self
            if recent_id == memory.id:
                continue
            
            # Calculate topic overlap
            recent_topic_set = set(t.lower() for t in recent_topics)
            overlap = topic_set & recent_topic_set
            
            if overlap:
                overlap_ratio = len(overlap) / max(len(topic_set), len(recent_topic_set), 1)
                
                if overlap_ratio >= self.config.topic_similarity_threshold:
                    assoc = Association.create(
                        source_id=memory.id,
                        target_id=recent_id,
                        association_type=AssociationType.CONTEXTUAL,
                        strength=overlap_ratio,
                        metadata={"shared_topics": list(overlap)}
                    )
                    associations.append(assoc)
        
        return associations
    
    def _update_recent(self, memory_id: UUID, topics: list[str]) -> None:
        """Update recent memory tracking"""
        self._recent_memories.append((memory_id, topics, utcnow()))
        
        # Trim to max size
        if len(self._recent_memories) > self._max_recent:
            self._recent_memories = self._recent_memories[-self._max_recent:]
    
    def clear_recent_context(self) -> None:
        """Clear recent memory context (e.g., for new conversation)"""
        self._recent_memories.clear()


class ChunkingStrategy:
    """Strategies for chunking long content into semantic units"""
    
    @staticmethod
    def by_sentences(text: str, max_sentences: int = 3) -> list[str]:
        """Chunk by sentence groups"""
        import re
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        for i in range(0, len(sentences), max_sentences):
            chunk = " ".join(sentences[i:i + max_sentences])
            if chunk.strip():
                chunks.append(chunk)
        
        return chunks
    
    @staticmethod
    def by_paragraphs(text: str) -> list[str]:
        """Chunk by paragraphs"""
        paragraphs = text.split("\n\n")
        return [p.strip() for p in paragraphs if p.strip()]
    
    @staticmethod
    def by_turns(text: str) -> list[str]:
        """Chunk by conversation turns"""
        import re
        # Split on User: or Assistant: markers
        pattern = r'(?=(?:User|Assistant):)'
        turns = re.split(pattern, text)
        return [t.strip() for t in turns if t.strip()]
    
    @staticmethod
    def by_token_estimate(text: str, max_tokens: int = 500) -> list[str]:
        """Chunk by estimated token count (rough: 4 chars per token)"""
        chars_per_token = 4
        max_chars = max_tokens * chars_per_token
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        sentences = text.replace("\n", " ").split(". ")
        
        for sentence in sentences:
            sentence_len = len(sentence) + 2  # +2 for ". "
            
            if current_length + sentence_len > max_chars and current_chunk:
                chunks.append(". ".join(current_chunk) + ".")
                current_chunk = []
                current_length = 0
            
            current_chunk.append(sentence)
            current_length += sentence_len
        
        if current_chunk:
            chunks.append(". ".join(current_chunk))
        
        return chunks
