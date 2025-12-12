"""
Consolidation Engine - Working to long-term memory transfer

Models the process of memory consolidation that occurs during rest/sleep:
1. Working memories are evaluated for significance
2. Significant memories are transferred to long-term storage
3. Details are stochastically fragmented (some lost, some preserved)
4. Associations are strengthened or weakened
5. Personality may be updated based on accumulated experience

This mirrors the human process where episodic memories are selectively
consolidated into semantic memory, with emotional significance as a key factor.
"""

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable, Iterator
from uuid import UUID

from ..core.types import (
    MemoryUnit,
    Association,
    ConsolidationLevel,
    ConsolidationReport,
    EmotionalGist,
    utcnow,
)
from ..storage.base import MemoryStorage


@dataclass
class ConsolidationConfig:
    """Configuration for the consolidation engine"""
    
    # Minimum strength to consolidate (0-1)
    min_strength_threshold: float = 0.3
    
    # Age threshold for consolidation (hours)
    min_age_hours: float = 1.0
    max_age_hours: float = 24.0
    
    # Fragmentation probabilities by consolidation level
    # probability of achieving each level during consolidation
    full_preservation_prob: float = 0.3
    partial_preservation_prob: float = 0.5
    gist_only_prob: float = 0.2  # Remainder
    
    # Emotional significance boost
    # High arousal/salience increases preservation probability
    emotional_preservation_boost: float = 0.3
    
    # Recall count threshold for guaranteed preservation
    recall_preservation_threshold: int = 3
    
    # Association decay during consolidation
    association_decay_rate: float = 0.1
    min_association_strength: float = 0.1
    
    # Batch size for processing
    batch_size: int = 50
    
    # Working memory cleanup
    cleanup_after_consolidation: bool = True
    
    # Personality update settings
    update_personality: bool = True
    personality_update_weight: float = 0.1


@dataclass
class FragmentationResult:
    """Result of fragmenting a memory during consolidation"""
    memory: MemoryUnit
    level: ConsolidationLevel
    details_lost: list[str] = field(default_factory=list)
    preserved_features: list[str] = field(default_factory=list)


class ConsolidationEngine:
    """
    Handles the transfer of memories from working to long-term storage.
    
    Models the selective consolidation process:
    - Emotionally significant memories are more likely to be preserved fully
    - Frequently recalled memories are protected from fragmentation
    - Details are stochastically lost while emotional gist persists
    - Associations between memories are pruned and strengthened
    """
    
    def __init__(
        self,
        storage: MemoryStorage,
        config: ConsolidationConfig | None = None,
        personality_callback: Callable[[list[MemoryUnit]], dict] | None = None,
    ):
        self.storage = storage
        self.config = config or ConsolidationConfig()
        self.personality_callback = personality_callback
    
    def run_consolidation(
        self,
        force: bool = False,
    ) -> ConsolidationReport:
        """
        Run the consolidation process on working memories.
        
        Args:
            force: If True, consolidate regardless of age thresholds
            
        Returns:
            ConsolidationReport with details of what was processed
        """
        report = ConsolidationReport()
        
        # 1. Get candidate memories from working memory
        candidates = self._get_consolidation_candidates(force)
        
        # 2. Process each candidate
        consolidated_memories = []
        for memory in candidates:
            result = self._consolidate_memory(memory, force)
            
            if result:
                report.consolidated.append((result.memory.id, result.level))
                consolidated_memories.append(result.memory)
                
                # Save consolidated memory
                self.storage.update(result.memory)
            else:
                # Memory didn't meet threshold - discard
                report.discarded.append(memory.id)
                if self.config.cleanup_after_consolidation:
                    self.storage.delete(memory.id)
        
        # 3. Decay associations
        decayed = self._decay_associations()
        report.associations_decayed = decayed
        
        # 4. Update personality if configured
        if self.config.update_personality and consolidated_memories and self.personality_callback:
            personality_updates = self.personality_callback(consolidated_memories)
            report.personality_updates = personality_updates
        
        return report
    
    def consolidate_single(
        self,
        memory: MemoryUnit,
        target_level: ConsolidationLevel | None = None,
    ) -> FragmentationResult | None:
        """
        Consolidate a single memory to a specific level.
        
        Args:
            memory: Memory to consolidate
            target_level: Desired consolidation level (or auto-determine)
            
        Returns:
            FragmentationResult or None if memory should be discarded
        """
        return self._consolidate_memory(memory, force=True, target_level=target_level)
    
    def _get_consolidation_candidates(self, force: bool) -> Iterator[MemoryUnit]:
        """Get memories eligible for consolidation"""
        now = utcnow()
        min_age = timedelta(hours=self.config.min_age_hours)
        max_age = timedelta(hours=self.config.max_age_hours)
        
        # Get recent unconsolidated memories
        recent = self.storage.get_recent(limit=500, include_consolidated=False)
        
        for memory in recent:
            if memory.is_consolidated:
                continue
            
            age = now - memory.created_at
            
            # Check age bounds (unless forced)
            if not force:
                if age < min_age:
                    continue  # Too young
                # Old memories should always be processed
            
            yield memory
    
    def _consolidate_memory(
        self,
        memory: MemoryUnit,
        force: bool = False,
        target_level: ConsolidationLevel | None = None,
    ) -> FragmentationResult | None:
        """Process a single memory for consolidation"""
        
        # Check strength threshold
        if memory.strength < self.config.min_strength_threshold and not force:
            return None  # Too weak, discard
        
        # Determine consolidation level
        level = target_level or self._determine_consolidation_level(memory)
        
        # Apply fragmentation
        result = self._apply_fragmentation(memory, level)
        
        # Mark as consolidated
        result.memory.is_consolidated = True
        result.memory.consolidation_level = level
        
        return result
    
    def _determine_consolidation_level(self, memory: MemoryUnit) -> ConsolidationLevel:
        """Determine appropriate consolidation level based on significance"""
        
        # Calculate preservation probability
        base_full_prob = self.config.full_preservation_prob
        base_partial_prob = self.config.partial_preservation_prob
        
        # Recall count boost - frequently recalled memories preserved better
        if memory.recall_count >= self.config.recall_preservation_threshold:
            return ConsolidationLevel.FULL
        
        recall_boost = memory.recall_count * 0.1
        
        # Emotional significance boost
        emotional_boost = 0
        gist = memory.content.emotional_gist
        
        # High arousal memories more likely preserved
        if gist.arousal > 0.7:
            emotional_boost += self.config.emotional_preservation_boost * gist.arousal
        
        # Extreme valence (very positive or negative) more likely preserved
        if abs(gist.valence) > 0.7:
            emotional_boost += self.config.emotional_preservation_boost * abs(gist.valence)
        
        # Strength contributes
        strength_boost = (memory.strength - 0.5) * 0.2
        
        # Calculate final probabilities
        full_prob = min(0.9, base_full_prob + emotional_boost + recall_boost + strength_boost)
        partial_prob = base_partial_prob
        
        # Roll the dice
        roll = random.random()
        
        if roll < full_prob:
            return ConsolidationLevel.FULL
        elif roll < full_prob + partial_prob:
            return ConsolidationLevel.PARTIAL
        else:
            return ConsolidationLevel.GIST_ONLY
    
    def _apply_fragmentation(
        self,
        memory: MemoryUnit,
        level: ConsolidationLevel,
    ) -> FragmentationResult:
        """Apply stochastic fragmentation based on consolidation level"""
        
        details_lost = []
        preserved = []
        
        if level == ConsolidationLevel.FULL:
            # Preserve everything
            preserved = ["raw_text", "summary", "emotional_gist", "embeddings"]
            
        elif level == ConsolidationLevel.PARTIAL:
            # Keep summary and gist, fragment raw text
            preserved = ["summary", "emotional_gist", "embeddings"]
            
            if memory.content.raw_text:
                # Fragment raw text - keep random portions
                original = memory.content.raw_text
                fragments = self._fragment_text(original)
                memory.content.raw_text = fragments
                details_lost.append("partial_raw_text")
            
            # Maybe lose some topic anchors
            if random.random() < 0.3 and len(memory.content.emotional_gist.topic_anchors) > 2:
                lost = memory.content.emotional_gist.topic_anchors.pop()
                details_lost.append(f"topic:{lost}")
                
        else:  # GIST_ONLY
            # Keep only emotional core
            preserved = ["emotional_gist", "gist_embedding"]
            
            # Clear raw text
            if memory.content.raw_text:
                details_lost.append("raw_text")
                memory.content.raw_text = None
            
            # Reduce summary to essence
            if memory.content.summary:
                details_lost.append("summary")
                # Keep only the gist essence as summary
                memory.content.summary = memory.content.emotional_gist.essence
            
            # Clear content embedding (keep gist embedding)
            if memory.content.embedding:
                details_lost.append("content_embedding")
                memory.content.embedding = []
            
            # Reduce topic anchors
            gist = memory.content.emotional_gist
            if len(gist.topic_anchors) > 2:
                kept = random.sample(gist.topic_anchors, 2)
                lost_topics = set(gist.topic_anchors) - set(kept)
                for t in lost_topics:
                    details_lost.append(f"topic:{t}")
                gist.topic_anchors = kept
            
            # Reduce salience tags
            if len(gist.salience_tags) > 2:
                kept = random.sample(gist.salience_tags, 2)
                lost_tags = set(gist.salience_tags) - set(kept)
                for t in lost_tags:
                    details_lost.append(f"salience:{t}")
                gist.salience_tags = kept
        
        return FragmentationResult(
            memory=memory,
            level=level,
            details_lost=details_lost,
            preserved_features=preserved,
        )
    
    def _fragment_text(self, text: str, keep_ratio: float = 0.4) -> str:
        """
        Fragment text, keeping emotionally significant parts.
        
        Simulates how details fade but key moments remain.
        """
        sentences = text.replace('\n', ' ').split('. ')
        
        if len(sentences) <= 2:
            return text  # Too short to fragment
        
        # Keep first and last (primacy/recency effects)
        kept = [sentences[0]]
        
        # Randomly keep some middle sentences
        middle = sentences[1:-1]
        n_keep = max(1, int(len(middle) * keep_ratio))
        kept_middle = random.sample(middle, min(n_keep, len(middle)))
        
        # Sort by original position
        kept_indices = {sentences.index(s): s for s in kept_middle}
        kept.extend(s for _, s in sorted(kept_indices.items()))
        
        if sentences[-1] != sentences[0]:
            kept.append(sentences[-1])
        
        # Mark fragmentation with ellipsis
        result = ". ".join(kept)
        if len(kept) < len(sentences):
            result = "[...] " + result + " [...]"
        
        return result
    
    def _decay_associations(self) -> int:
        """Apply decay to associations during consolidation"""
        # This would typically be done in the storage layer
        # Here we track how many were affected
        
        # Get all associations and decay them
        # This is a simplified version - in production you'd batch this
        decayed_count = 0
        
        # Storage backend handles the actual decay
        try:
            self.storage.apply_decay(
                memory_half_life_days=30,
                association_half_life_days=14,
            )
            decayed_count = -1  # Unknown exact count
        except Exception:
            pass
        
        return decayed_count
    
    def should_consolidate(self) -> bool:
        """Check if consolidation should be run"""
        # Get count of working memory items
        stats = self.storage.get_stats()
        
        working_count = stats.get("working_memory_count", 0)
        
        # Run if we have enough items
        return working_count >= self.config.batch_size // 2
    
    def get_consolidation_preview(self) -> dict:
        """Preview what would be consolidated without doing it"""
        candidates = list(self._get_consolidation_candidates(force=False))
        
        would_consolidate = []
        would_discard = []
        
        for memory in candidates:
            if memory.strength >= self.config.min_strength_threshold:
                level = self._determine_consolidation_level(memory)
                would_consolidate.append({
                    "id": str(memory.id),
                    "strength": memory.strength,
                    "recall_count": memory.recall_count,
                    "predicted_level": level.value,
                })
            else:
                would_discard.append({
                    "id": str(memory.id),
                    "strength": memory.strength,
                    "reason": "below_threshold",
                })
        
        return {
            "total_candidates": len(candidates),
            "would_consolidate": would_consolidate,
            "would_discard": would_discard,
        }


class ConsolidationScheduler:
    """Schedules and manages consolidation runs"""
    
    def __init__(
        self,
        engine: ConsolidationEngine,
        interval_hours: float = 6.0,
        quiet_hours: tuple[int, int] = (2, 6),  # 2am-6am
    ):
        self.engine = engine
        self.interval_hours = interval_hours
        self.quiet_hours = quiet_hours
        self.last_run: datetime | None = None
    
    def should_run(self) -> bool:
        """Check if consolidation should run now"""
        now = utcnow()
        
        # Check if in quiet hours (preferred consolidation time)
        hour = now.hour
        in_quiet_hours = self.quiet_hours[0] <= hour < self.quiet_hours[1]
        
        # Check interval
        if self.last_run:
            hours_since = (now - self.last_run).total_seconds() / 3600
            if hours_since < self.interval_hours and not in_quiet_hours:
                return False
        
        # Check if there's work to do
        return self.engine.should_consolidate()
    
    def run_if_needed(self) -> ConsolidationReport | None:
        """Run consolidation if conditions are met"""
        if not self.should_run():
            return None
        
        report = self.engine.run_consolidation()
        self.last_run = utcnow()
        
        return report
