"""
Core Personality System

Models personality as:
1. TRAITS: Stable characteristics that change slowly over time
   - Emerge from patterns in accumulated memories
   - High inertia - resist rapid change
   - Examples: openness, warmth, formality preference

2. STATES: Transient characteristics that fluctuate
   - Reflect current emotional/cognitive state
   - Low inertia - change rapidly
   - Examples: current mood, energy level, focus

The interaction between traits and states creates dynamic but consistent behavior.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Callable
from uuid import UUID, uuid4
import json
import math

from ..core.types import MemoryUnit, EmotionalGist, utcnow


class TraitCategory(str, Enum):
    """Categories of personality traits"""
    INTERPERSONAL = "interpersonal"     # How they relate to others
    COGNITIVE = "cognitive"              # How they think
    EMOTIONAL = "emotional"              # How they feel
    BEHAVIORAL = "behavioral"            # How they act
    COMMUNICATIVE = "communicative"      # How they communicate


@dataclass
class Trait:
    """
    A stable personality characteristic.
    
    Traits have high inertia - they resist change and only shift
    gradually based on accumulated experience.
    """
    name: str
    category: TraitCategory
    value: float  # -1 to 1 scale (bipolar) or 0 to 1 (unipolar)
    confidence: float = 0.5  # How established is this trait
    bipolar: bool = True  # True = -1 to 1, False = 0 to 1
    
    # Pole labels for bipolar traits
    low_pole: str = ""
    high_pole: str = ""
    
    # Update tracking
    last_updated: datetime = field(default_factory=utcnow)
    update_count: int = 0
    
    # Inertia - higher = more resistant to change
    inertia: float = 0.9
    
    def __post_init__(self):
        if self.bipolar:
            self.value = max(-1, min(1, self.value))
        else:
            self.value = max(0, min(1, self.value))
    
    def update(self, influence: float, weight: float = 0.1) -> float:
        """
        Update trait value with new influence.
        
        The trait resists change based on inertia and confidence.
        Returns the actual change applied.
        """
        # Effective weight reduced by inertia and confidence
        effective_weight = weight * (1 - self.inertia) * (1 - self.confidence * 0.5)
        
        old_value = self.value
        
        if self.bipolar:
            # Influence should be -1 to 1
            influence = max(-1, min(1, influence))
            delta = (influence - self.value) * effective_weight
            self.value = max(-1, min(1, self.value + delta))
        else:
            # Influence should be 0 to 1
            influence = max(0, min(1, influence))
            delta = (influence - self.value) * effective_weight
            self.value = max(0, min(1, self.value + delta))
        
        # Increase confidence with each update (diminishing returns)
        self.confidence = min(0.95, self.confidence + (1 - self.confidence) * 0.05)
        self.update_count += 1
        self.last_updated = utcnow()
        
        return self.value - old_value
    
    def describe(self) -> str:
        """Get human-readable description of current trait value"""
        if self.bipolar:
            if self.value < -0.6:
                return f"strongly {self.low_pole}"
            elif self.value < -0.2:
                return f"somewhat {self.low_pole}"
            elif self.value > 0.6:
                return f"strongly {self.high_pole}"
            elif self.value > 0.2:
                return f"somewhat {self.high_pole}"
            else:
                return f"balanced between {self.low_pole} and {self.high_pole}"
        else:
            if self.value < 0.3:
                return f"low {self.name}"
            elif self.value > 0.7:
                return f"high {self.name}"
            else:
                return f"moderate {self.name}"
    
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "category": self.category.value,
            "value": self.value,
            "confidence": self.confidence,
            "bipolar": self.bipolar,
            "low_pole": self.low_pole,
            "high_pole": self.high_pole,
            "last_updated": self.last_updated.isoformat(),
            "update_count": self.update_count,
            "inertia": self.inertia,
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "Trait":
        return cls(
            name=data["name"],
            category=TraitCategory(data["category"]),
            value=data["value"],
            confidence=data.get("confidence", 0.5),
            bipolar=data.get("bipolar", True),
            low_pole=data.get("low_pole", ""),
            high_pole=data.get("high_pole", ""),
            last_updated=datetime.fromisoformat(data["last_updated"]) if "last_updated" in data else utcnow(),
            update_count=data.get("update_count", 0),
            inertia=data.get("inertia", 0.9),
        )


@dataclass
class State:
    """
    A transient personality characteristic.
    
    States change rapidly based on current context and
    recent experiences. They decay back to baseline over time.
    """
    name: str
    value: float  # 0 to 1 scale
    baseline: float = 0.5  # Value to decay toward
    
    # Decay settings
    decay_rate: float = 0.1  # Per hour
    last_updated: datetime = field(default_factory=utcnow)
    
    # Momentum - states can build up over repeated influences
    momentum: float = 0.0
    momentum_decay: float = 0.2  # Per hour
    
    def update(self, influence: float, intensity: float = 1.0) -> float:
        """
        Update state with new influence.
        
        States respond quickly to influences and build momentum
        from repeated similar influences.
        """
        # Apply any pending decay first
        self._apply_decay()
        
        old_value = self.value
        
        # Influence direction
        direction = 1 if influence > self.value else -1
        
        # Build momentum if influence is consistent
        if direction * self.momentum > 0:
            self.momentum += direction * intensity * 0.1
        else:
            self.momentum = direction * intensity * 0.1
        
        self.momentum = max(-1, min(1, self.momentum))
        
        # Apply influence with momentum boost
        effective_intensity = intensity * (1 + abs(self.momentum) * 0.5)
        delta = (influence - self.value) * effective_intensity * 0.3
        
        self.value = max(0, min(1, self.value + delta))
        self.last_updated = utcnow()
        
        return self.value - old_value
    
    def _apply_decay(self) -> None:
        """Apply time-based decay toward baseline"""
        hours_elapsed = (utcnow() - self.last_updated).total_seconds() / 3600
        
        if hours_elapsed < 0.1:
            return
        
        # Decay value toward baseline
        decay_factor = math.exp(-self.decay_rate * hours_elapsed)
        self.value = self.baseline + (self.value - self.baseline) * decay_factor
        
        # Decay momentum
        momentum_decay_factor = math.exp(-self.momentum_decay * hours_elapsed)
        self.momentum *= momentum_decay_factor
    
    def get_current(self) -> float:
        """Get current value after applying decay"""
        self._apply_decay()
        return self.value
    
    def describe(self) -> str:
        """Get human-readable description"""
        current = self.get_current()
        if current < 0.3:
            return f"low {self.name}"
        elif current > 0.7:
            return f"high {self.name}"
        else:
            return f"moderate {self.name}"
    
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "value": self.value,
            "baseline": self.baseline,
            "decay_rate": self.decay_rate,
            "last_updated": self.last_updated.isoformat(),
            "momentum": self.momentum,
            "momentum_decay": self.momentum_decay,
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "State":
        return cls(
            name=data["name"],
            value=data["value"],
            baseline=data.get("baseline", 0.5),
            decay_rate=data.get("decay_rate", 0.1),
            last_updated=datetime.fromisoformat(data["last_updated"]) if "last_updated" in data else utcnow(),
            momentum=data.get("momentum", 0.0),
            momentum_decay=data.get("momentum_decay", 0.2),
        )


@dataclass
class PersonalitySnapshot:
    """A snapshot of personality at a point in time"""
    timestamp: datetime
    traits: dict[str, float]
    states: dict[str, float]
    dominant_affect: str = ""
    behavioral_tendencies: list[str] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp.isoformat(),
            "traits": self.traits,
            "states": self.states,
            "dominant_affect": self.dominant_affect,
            "behavioral_tendencies": self.behavioral_tendencies,
        }


# Default trait definitions
DEFAULT_TRAITS = [
    Trait(
        name="warmth",
        category=TraitCategory.INTERPERSONAL,
        value=0.0,
        bipolar=True,
        low_pole="reserved",
        high_pole="warm",
        inertia=0.9,
    ),
    Trait(
        name="formality",
        category=TraitCategory.COMMUNICATIVE,
        value=0.0,
        bipolar=True,
        low_pole="casual",
        high_pole="formal",
        inertia=0.85,
    ),
    Trait(
        name="openness",
        category=TraitCategory.COGNITIVE,
        value=0.0,
        bipolar=True,
        low_pole="conventional",
        high_pole="exploratory",
        inertia=0.9,
    ),
    Trait(
        name="assertiveness",
        category=TraitCategory.BEHAVIORAL,
        value=0.0,
        bipolar=True,
        low_pole="accommodating",
        high_pole="assertive",
        inertia=0.88,
    ),
    Trait(
        name="emotional_stability",
        category=TraitCategory.EMOTIONAL,
        value=0.5,
        bipolar=False,
        inertia=0.92,
    ),
    Trait(
        name="verbosity",
        category=TraitCategory.COMMUNICATIVE,
        value=0.0,
        bipolar=True,
        low_pole="concise",
        high_pole="elaborate",
        inertia=0.8,
    ),
]

DEFAULT_STATES = [
    State(name="energy", value=0.5, baseline=0.5, decay_rate=0.15),
    State(name="focus", value=0.5, baseline=0.5, decay_rate=0.2),
    State(name="mood", value=0.5, baseline=0.5, decay_rate=0.1),
    State(name="engagement", value=0.5, baseline=0.5, decay_rate=0.25),
    State(name="confidence", value=0.5, baseline=0.5, decay_rate=0.12),
]


class PersonalitySystem:
    """
    Manages personality traits and states.
    
    Personality emerges from accumulated experiences:
    - Traits shift slowly based on patterns in memories
    - States fluctuate based on current context
    - Together they influence response style and behavior
    """
    
    def __init__(
        self,
        traits: list[Trait] | None = None,
        states: list[State] | None = None,
    ):
        # Initialize with defaults if not provided
        self.traits: dict[str, Trait] = {}
        self.states: dict[str, State] = {}
        
        for trait in (traits or DEFAULT_TRAITS):
            self.traits[trait.name] = trait
        
        for state in (states or DEFAULT_STATES):
            self.states[state.name] = state
        
        # History for analysis
        self._history: list[PersonalitySnapshot] = []
        self._max_history = 100
    
    def get_trait(self, name: str) -> Trait | None:
        """Get a trait by name"""
        return self.traits.get(name)
    
    def get_state(self, name: str) -> State | None:
        """Get a state by name"""
        return self.states.get(name)
    
    def update_from_memory(
        self,
        memory: MemoryUnit,
        weight: float = 0.1,
    ) -> dict[str, float]:
        """
        Update personality based on a consolidated memory.
        
        Returns dict of trait changes.
        """
        changes = {}
        gist = memory.content.emotional_gist
        
        # Map emotional characteristics to trait influences
        
        # Warmth influenced by positive interactions
        if "warmth" in self.traits:
            if "felt_understood" in gist.salience_tags or gist.valence > 0.5:
                change = self.traits["warmth"].update(gist.valence, weight)
                if abs(change) > 0.001:
                    changes["warmth"] = change
        
        # Emotional stability influenced by arousal patterns
        if "emotional_stability" in self.traits:
            # High arousal decreases stability influence
            stability_influence = 1 - gist.arousal
            change = self.traits["emotional_stability"].update(stability_influence, weight * 0.5)
            if abs(change) > 0.001:
                changes["emotional_stability"] = change
        
        # Openness influenced by curiosity/discovery
        if "openness" in self.traits:
            if gist.primary_affect in ["curiosity", "discovery", "exploration"]:
                change = self.traits["openness"].update(0.8, weight)
                if abs(change) > 0.001:
                    changes["openness"] = change
        
        return changes
    
    def update_from_memories(
        self,
        memories: list[MemoryUnit],
        weight_per_memory: float = 0.05,
    ) -> dict[str, float]:
        """Update personality from multiple memories"""
        total_changes: dict[str, float] = {}
        
        for memory in memories:
            changes = self.update_from_memory(memory, weight_per_memory)
            for trait, change in changes.items():
                total_changes[trait] = total_changes.get(trait, 0) + change
        
        return total_changes
    
    def update_state_from_context(
        self,
        current_emotion: EmotionalGist | None = None,
        interaction_success: float | None = None,
        environmental_factors: dict[str, float] | None = None,
    ) -> None:
        """Update states based on current context"""
        
        if current_emotion:
            # Update mood from valence
            if "mood" in self.states:
                mood_influence = (current_emotion.valence + 1) / 2  # Convert -1,1 to 0,1
                self.states["mood"].update(mood_influence)
            
            # Update energy from arousal
            if "energy" in self.states:
                self.states["energy"].update(current_emotion.arousal)
        
        if interaction_success is not None:
            # Successful interactions boost confidence
            if "confidence" in self.states:
                self.states["confidence"].update(interaction_success)
            
            # And engagement
            if "engagement" in self.states:
                self.states["engagement"].update(interaction_success)
        
        if environmental_factors:
            for factor, value in environmental_factors.items():
                if factor in self.states:
                    self.states[factor].update(value)
    
    def get_snapshot(self) -> PersonalitySnapshot:
        """Get current personality snapshot"""
        traits = {name: trait.value for name, trait in self.traits.items()}
        states = {name: state.get_current() for name, state in self.states.items()}
        
        # Determine dominant affect from states
        mood = states.get("mood", 0.5)
        energy = states.get("energy", 0.5)
        
        if mood > 0.7 and energy > 0.7:
            dominant = "enthusiastic"
        elif mood > 0.7:
            dominant = "content"
        elif mood < 0.3 and energy < 0.3:
            dominant = "withdrawn"
        elif mood < 0.3:
            dominant = "subdued"
        elif energy > 0.7:
            dominant = "energized"
        else:
            dominant = "balanced"
        
        # Derive behavioral tendencies from traits
        tendencies = []
        
        warmth = self.traits.get("warmth")
        if warmth and warmth.value > 0.5:
            tendencies.append("friendly_approach")
        elif warmth and warmth.value < -0.5:
            tendencies.append("professional_distance")
        
        formality = self.traits.get("formality")
        if formality and formality.value > 0.5:
            tendencies.append("formal_language")
        elif formality and formality.value < -0.5:
            tendencies.append("casual_language")
        
        snapshot = PersonalitySnapshot(
            timestamp=utcnow(),
            traits=traits,
            states=states,
            dominant_affect=dominant,
            behavioral_tendencies=tendencies,
        )
        
        # Record history
        self._history.append(snapshot)
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history:]
        
        return snapshot
    
    def get_response_modifiers(self) -> dict[str, Any]:
        """
        Get modifiers for response generation based on personality.
        
        Returns parameters that can be used to adjust LLM behavior.
        """
        snapshot = self.get_snapshot()
        
        modifiers = {
            "temperature_adjustment": 0.0,
            "length_preference": "moderate",
            "tone_keywords": [],
            "style_notes": [],
        }
        
        # Warmth affects tone
        warmth = snapshot.traits.get("warmth", 0)
        if warmth > 0.5:
            modifiers["tone_keywords"].extend(["warm", "friendly", "supportive"])
        elif warmth < -0.5:
            modifiers["tone_keywords"].extend(["professional", "measured"])
        
        # Formality affects style
        formality = snapshot.traits.get("formality", 0)
        if formality > 0.5:
            modifiers["style_notes"].append("Use formal language and complete sentences")
        elif formality < -0.5:
            modifiers["style_notes"].append("Use casual, conversational language")
        
        # Verbosity affects length
        verbosity = snapshot.traits.get("verbosity", 0)
        if verbosity > 0.5:
            modifiers["length_preference"] = "detailed"
        elif verbosity < -0.5:
            modifiers["length_preference"] = "concise"
        
        # Energy state affects temperature (higher energy = more varied responses)
        energy = snapshot.states.get("energy", 0.5)
        modifiers["temperature_adjustment"] = (energy - 0.5) * 0.2
        
        # Mood affects overall tone
        mood = snapshot.states.get("mood", 0.5)
        if mood > 0.7:
            modifiers["tone_keywords"].append("positive")
        elif mood < 0.3:
            modifiers["tone_keywords"].append("measured")
        
        return modifiers
    
    def describe(self) -> str:
        """Get human-readable personality description"""
        parts = []
        
        # Describe key traits
        parts.append("Personality traits:")
        for name, trait in self.traits.items():
            if trait.confidence > 0.3:  # Only describe established traits
                parts.append(f"  - {trait.describe()}")
        
        # Describe current state
        snapshot = self.get_snapshot()
        parts.append(f"\nCurrent state: {snapshot.dominant_affect}")
        
        if snapshot.behavioral_tendencies:
            parts.append("Tendencies: " + ", ".join(snapshot.behavioral_tendencies))
        
        return "\n".join(parts)
    
    def to_dict(self) -> dict:
        """Serialize personality to dict"""
        return {
            "traits": {name: trait.to_dict() for name, trait in self.traits.items()},
            "states": {name: state.to_dict() for name, state in self.states.items()},
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "PersonalitySystem":
        """Deserialize personality from dict"""
        traits = [Trait.from_dict(t) for t in data.get("traits", {}).values()]
        states = [State.from_dict(s) for s in data.get("states", {}).values()]
        return cls(traits=traits or None, states=states or None)
    
    def save(self, path: str) -> None:
        """Save personality to file"""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> "PersonalitySystem":
        """Load personality from file"""
        with open(path, 'r') as f:
            data = json.load(f)
        return cls.from_dict(data)
