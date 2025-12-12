"""
Contamination Engine - Models reconstructive memory recall

Human memory is not a recording - it's reconstructive. Each time we recall
a memory, we subtly modify it based on:
1. Current emotional state
2. Context of recall
3. Related memories activated during retrieval
4. Time elapsed since formation

This engine simulates these effects, making memories "alive" rather than static.
"""

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable
from uuid import UUID

from ..core.types import (
    MemoryUnit,
    EmotionalGist,
    RecallEvent,
    ContaminationReport,
    RecallContext,
    utcnow,
)
from ..llm.base import LLMBackend


@dataclass
class ContaminationConfig:
    """Configuration for the contamination engine"""
    
    # Base contamination rate (0-1)
    # Higher = more modification per recall
    base_intensity: float = 0.1
    
    # Temperature affects randomness of changes
    temperature: float = 0.7
    
    # Emotional state influence
    # How much current emotion colors the memory
    emotional_bleed: float = 0.2
    
    # Time decay multiplier
    # Older memories are more susceptible to contamination
    age_multiplier: float = 0.1
    
    # Spike probability - chance of major contamination event
    spike_probability: float = 0.05
    spike_intensity: float = 0.5
    
    # Minimum time between contaminations (hours)
    min_interval_hours: float = 1.0
    
    # Which content levels can be modified
    modify_raw_text: bool = False  # Usually preserve raw
    modify_summary: bool = True
    modify_gist: bool = True
    modify_embedding: bool = False  # Usually too expensive
    
    # Strength boost from recall
    recall_strength_boost: float = 0.1
    
    # Maximum recall count before memory "solidifies"
    solidification_threshold: int = 10


@dataclass 
class ContaminationContext:
    """Context affecting how contamination occurs"""
    current_emotion: EmotionalGist | None = None
    related_memories: list[MemoryUnit] = field(default_factory=list)
    recall_trigger: str = ""
    environmental_cues: list[str] = field(default_factory=list)


class ContaminationEngine:
    """
    Simulates reconstructive memory modification during recall.
    
    Based on cognitive psychology research showing that:
    - Memory retrieval is an active reconstruction, not playback
    - Each recall strengthens but also modifies the memory
    - Emotional state at recall colors the memory
    - Related activated memories can "bleed into" each other
    - Older memories are more malleable
    """
    
    def __init__(
        self,
        llm: LLMBackend | None = None,
        config: ContaminationConfig | None = None,
    ):
        self.llm = llm
        self.config = config or ContaminationConfig()
    
    def contaminate(
        self,
        memory: MemoryUnit,
        context: ContaminationContext | None = None,
    ) -> tuple[MemoryUnit, ContaminationReport]:
        """
        Apply contamination to a memory during recall.
        
        Args:
            memory: The memory being recalled
            context: Current context affecting contamination
            
        Returns:
            Tuple of (modified memory, contamination report)
        """
        context = context or ContaminationContext()
        changes: list[dict] = []
        
        # Check if memory has solidified (recalled too many times)
        if memory.recall_count >= self.config.solidification_threshold:
            return self._strengthen_only(memory, context)
        
        # Check minimum interval
        if memory.last_recalled:
            hours_since = (utcnow() - memory.last_recalled).total_seconds() / 3600
            if hours_since < self.config.min_interval_hours:
                return self._strengthen_only(memory, context)
        
        # Calculate contamination intensity
        intensity = self._calculate_intensity(memory, context)
        
        # Check for contamination spike
        is_spike = random.random() < self.config.spike_probability
        if is_spike:
            intensity = max(intensity, self.config.spike_intensity)
        
        # Apply modifications based on intensity
        if intensity > 0.01:  # Threshold to avoid trivial changes
            if self.config.modify_gist:
                gist_changes = self._contaminate_gist(memory, context, intensity)
                changes.extend(gist_changes)
            
            if self.config.modify_summary and self.llm:
                summary_changes = self._contaminate_summary(memory, context, intensity)
                changes.extend(summary_changes)
        
        # Always strengthen on recall
        memory = self._apply_strength_boost(memory)
        
        # Record recall event
        recall_event = RecallEvent(
            timestamp=utcnow(),
            trigger_context=context.recall_trigger,
            contamination_intensity=intensity,
            changes=changes,
        )
        memory.recall_history.append(recall_event)
        memory.recall_count += 1
        memory.last_recalled = utcnow()
        
        report = ContaminationReport(
            memory_id=memory.id,
            intensity=intensity,
            contamination_type="spike" if is_spike else "normal",
            changes=changes,
        )
        
        return memory, report
    
    def _calculate_intensity(
        self,
        memory: MemoryUnit,
        context: ContaminationContext,
    ) -> float:
        """Calculate contamination intensity based on factors"""
        intensity = self.config.base_intensity
        
        # Age factor - older memories more susceptible
        age_days = (utcnow() - memory.created_at).days
        age_factor = 1 + (age_days * self.config.age_multiplier / 30)  # Normalize to months
        intensity *= min(age_factor, 3.0)  # Cap at 3x
        
        # Emotional mismatch factor
        if context.current_emotion and memory.content.emotional_gist:
            valence_diff = abs(
                context.current_emotion.valence - memory.content.emotional_gist.valence
            )
            intensity *= 1 + (valence_diff * self.config.emotional_bleed)
        
        # Recall count factor - frequently recalled memories more stable
        stability = 1 - (memory.recall_count / self.config.solidification_threshold)
        intensity *= max(stability, 0.1)
        
        # Memory strength factor - weak memories more susceptible
        intensity *= (2 - memory.strength)
        
        # Temperature randomization
        intensity *= random.uniform(1 - self.config.temperature, 1 + self.config.temperature)
        
        return min(max(intensity, 0), 1)  # Clamp to [0, 1]
    
    def _contaminate_gist(
        self,
        memory: MemoryUnit,
        context: ContaminationContext,
        intensity: float,
    ) -> list[dict]:
        """Apply contamination to emotional gist"""
        changes = []
        gist = memory.content.emotional_gist
        
        # Valence drift toward current emotion
        if context.current_emotion and random.random() < intensity:
            old_valence = gist.valence
            drift = (context.current_emotion.valence - gist.valence) * intensity * 0.3
            gist.valence = max(-1, min(1, gist.valence + drift))
            
            if abs(drift) > 0.05:
                changes.append({
                    "field": "gist.valence",
                    "old": old_valence,
                    "new": gist.valence,
                    "cause": "emotional_bleed",
                })
        
        # Arousal drift (tends toward moderate over time)
        if random.random() < intensity * 0.5:
            old_arousal = gist.arousal
            # Drift toward 0.5 (moderate arousal)
            drift = (0.5 - gist.arousal) * intensity * 0.2
            gist.arousal = max(0, min(1, gist.arousal + drift))
            
            if abs(drift) > 0.05:
                changes.append({
                    "field": "gist.arousal",
                    "old": old_arousal,
                    "new": gist.arousal,
                    "cause": "arousal_decay",
                })
        
        # Topic contamination from related memories
        if context.related_memories and random.random() < intensity * 0.3:
            for related in context.related_memories[:2]:  # Limit influence
                related_topics = set(related.content.emotional_gist.topic_anchors)
                current_topics = set(gist.topic_anchors)
                
                # Chance to adopt a related topic
                new_topics = related_topics - current_topics
                if new_topics and random.random() < intensity:
                    adopted = random.choice(list(new_topics))
                    gist.topic_anchors.append(adopted)
                    changes.append({
                        "field": "gist.topic_anchors",
                        "action": "added",
                        "value": adopted,
                        "cause": "association_bleed",
                        "source_memory": str(related.id),
                    })
        
        # Salience tag decay (less salient tags may be forgotten)
        if len(gist.salience_tags) > 2 and random.random() < intensity * 0.2:
            removed = gist.salience_tags.pop(random.randint(0, len(gist.salience_tags) - 1))
            changes.append({
                "field": "gist.salience_tags",
                "action": "removed",
                "value": removed,
                "cause": "salience_decay",
            })
        
        return changes
    
    def _contaminate_summary(
        self,
        memory: MemoryUnit,
        context: ContaminationContext,
        intensity: float,
    ) -> list[dict]:
        """Apply contamination to summary using LLM"""
        if not self.llm or not memory.content.summary:
            return []
        
        changes = []
        
        # Only modify summary for significant contamination
        if intensity < 0.3:
            return changes
        
        # Build context for LLM
        current_emotion_desc = ""
        if context.current_emotion:
            current_emotion_desc = f"""
Current emotional state during recall:
- Feeling: {context.current_emotion.primary_affect}
- Valence: {context.current_emotion.valence:.2f}
- Arousal: {context.current_emotion.arousal:.2f}"""
        
        related_context = ""
        if context.related_memories:
            related_summaries = [m.content.summary for m in context.related_memories[:2] if m.content.summary]
            if related_summaries:
                related_context = f"\nRelated memories also activated:\n" + "\n".join(f"- {s}" for s in related_summaries)
        
        system = """You are simulating human memory reconstruction. When humans recall memories, 
they don't play back recordings - they reconstruct the memory, often subtly modifying it based on 
current emotional state and related memories.

Make SUBTLE modifications that feel natural - not dramatic rewrites. The core facts should remain 
but emotional coloring and minor details may shift."""

        prompt = f"""Original memory summary:
"{memory.content.summary}"

{current_emotion_desc}
{related_context}

Contamination intensity: {intensity:.2f} (0=no change, 1=significant drift)

Reconstruct this memory summary as someone might recall it, making subtle modifications 
based on their current state. Changes should be proportional to the intensity.

Return ONLY the modified summary, no explanation."""

        try:
            response = self.llm.complete(
                prompt,
                system=system,
                temperature=self.config.temperature,
                max_tokens=200,
            )
            
            new_summary = response.content.strip().strip('"')
            
            if new_summary != memory.content.summary:
                old_summary = memory.content.summary
                memory.content.summary = new_summary
                changes.append({
                    "field": "summary",
                    "old": old_summary,
                    "new": new_summary,
                    "cause": "reconstruction",
                })
        except Exception:
            pass  # Fail silently on LLM errors
        
        return changes
    
    def _apply_strength_boost(self, memory: MemoryUnit) -> MemoryUnit:
        """Boost memory strength from recall"""
        boost = self.config.recall_strength_boost
        
        # Diminishing returns - less boost for frequently recalled memories
        effective_boost = boost * (1 - memory.recall_count / (self.config.solidification_threshold * 2))
        effective_boost = max(effective_boost, 0.01)
        
        memory.strength = min(memory.strength + effective_boost, 1.5)
        return memory
    
    def _strengthen_only(
        self,
        memory: MemoryUnit,
        context: ContaminationContext,
    ) -> tuple[MemoryUnit, ContaminationReport]:
        """Strengthen memory without contamination (solidified memories)"""
        memory = self._apply_strength_boost(memory)
        memory.recall_count += 1
        memory.last_recalled = utcnow()
        
        recall_event = RecallEvent(
            timestamp=utcnow(),
            trigger_context=context.recall_trigger,
            contamination_intensity=0,
            changes=[],
        )
        memory.recall_history.append(recall_event)
        
        report = ContaminationReport(
            memory_id=memory.id,
            intensity=0,
            contamination_type="none",
            changes=[],
        )
        
        return memory, report
    
    def simulate_time_decay_contamination(
        self,
        memory: MemoryUnit,
        days_elapsed: int,
    ) -> tuple[MemoryUnit, list[dict]]:
        """
        Simulate passive contamination from time passing.
        
        Even without active recall, memories drift over time.
        This simulates the gradual erosion of detail.
        """
        changes = []
        
        # Probability increases with time
        contamination_prob = min(0.5, days_elapsed * 0.02)
        
        if random.random() > contamination_prob:
            return memory, changes
        
        gist = memory.content.emotional_gist
        
        # Arousal decay (emotional intensity fades)
        if gist.arousal > 0.3:
            old_arousal = gist.arousal
            decay = min(0.1, days_elapsed * 0.005)
            gist.arousal = max(0.2, gist.arousal - decay)
            
            if abs(old_arousal - gist.arousal) > 0.02:
                changes.append({
                    "field": "gist.arousal",
                    "old": old_arousal,
                    "new": gist.arousal,
                    "cause": "time_decay",
                    "days": days_elapsed,
                })
        
        # Detail erosion - may lose salience tags
        if len(gist.salience_tags) > 1 and random.random() < contamination_prob * 0.5:
            # Remove least emotionally relevant tag (random for now)
            removed = gist.salience_tags.pop()
            changes.append({
                "field": "gist.salience_tags",
                "action": "removed",
                "value": removed,
                "cause": "time_decay",
                "days": days_elapsed,
            })
        
        return memory, changes
