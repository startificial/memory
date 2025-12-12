"""
Personality Dynamics - Advanced state changes and momentum

Models more complex personality dynamics:
1. Momentum effects - consistent experiences build up influence
2. Trait-state interactions - traits modulate state responses
3. Adaptive baselines - baselines shift based on sustained states
4. Personality signatures - characteristic response patterns
"""

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable

from ..core.types import MemoryUnit, EmotionalGist, utcnow
from .core import PersonalitySystem, Trait, State, PersonalitySnapshot


@dataclass
class MomentumConfig:
    """Configuration for momentum dynamics"""
    
    # Momentum accumulation rate
    accumulation_rate: float = 0.1
    
    # Maximum momentum magnitude
    max_momentum: float = 1.0
    
    # Decay rate per hour
    decay_rate: float = 0.15
    
    # Threshold for momentum to affect traits
    trait_influence_threshold: float = 0.5
    
    # How much sustained momentum affects baselines
    baseline_shift_rate: float = 0.01


@dataclass
class StateTransition:
    """Record of a state transition"""
    state_name: str
    from_value: float
    to_value: float
    trigger: str
    timestamp: datetime = field(default_factory=utcnow)
    momentum_at_time: float = 0.0


@dataclass
class PersonalitySignature:
    """
    A characteristic pattern of personality expression.
    
    Signatures emerge from consistent patterns and represent
    the "style" of personality expression.
    """
    name: str
    trait_weights: dict[str, float]  # Which traits contribute
    state_weights: dict[str, float]  # Which states contribute
    expression: str  # How this manifests
    
    def calculate_strength(
        self,
        traits: dict[str, float],
        states: dict[str, float],
    ) -> float:
        """Calculate how strongly this signature is expressed"""
        score = 0
        total_weight = 0
        
        for trait, weight in self.trait_weights.items():
            if trait in traits:
                score += traits[trait] * weight
                total_weight += abs(weight)
        
        for state, weight in self.state_weights.items():
            if state in states:
                score += states[state] * weight
                total_weight += abs(weight)
        
        if total_weight == 0:
            return 0
        
        return score / total_weight


# Common personality signatures
DEFAULT_SIGNATURES = [
    PersonalitySignature(
        name="enthusiastic_helper",
        trait_weights={"warmth": 0.4, "openness": 0.3},
        state_weights={"energy": 0.3, "mood": 0.3},
        expression="eager to help with positive energy",
    ),
    PersonalitySignature(
        name="thoughtful_analyst",
        trait_weights={"openness": 0.3, "formality": 0.2},
        state_weights={"focus": 0.4},
        expression="careful, analytical approach",
    ),
    PersonalitySignature(
        name="warm_confidant",
        trait_weights={"warmth": 0.5, "emotional_stability": 0.2},
        state_weights={"mood": 0.2, "engagement": 0.2},
        expression="supportive and understanding",
    ),
    PersonalitySignature(
        name="efficient_professional",
        trait_weights={"formality": 0.3, "verbosity": -0.3},
        state_weights={"focus": 0.3},
        expression="direct and business-like",
    ),
]


class PersonalityDynamics:
    """
    Advanced personality dynamics manager.
    
    Handles:
    - Momentum accumulation and decay
    - Trait-state interactions
    - Baseline adaptation
    - Signature expression
    """
    
    def __init__(
        self,
        personality: PersonalitySystem,
        config: MomentumConfig | None = None,
        signatures: list[PersonalitySignature] | None = None,
    ):
        self.personality = personality
        self.config = config or MomentumConfig()
        self.signatures = signatures or DEFAULT_SIGNATURES
        
        # Momentum tracking per trait
        self._trait_momentum: dict[str, float] = {
            name: 0.0 for name in personality.traits
        }
        
        # State transition history
        self._transitions: list[StateTransition] = []
        self._max_transitions = 200
        
        # Last update time
        self._last_update = utcnow()
    
    def process_experience(
        self,
        emotional_gist: EmotionalGist,
        intensity: float = 1.0,
    ) -> dict[str, float]:
        """
        Process an emotional experience and update personality dynamics.
        
        Returns changes applied to traits.
        """
        self._apply_momentum_decay()
        
        changes = {}
        
        # Map emotional gist to trait influences
        influences = self._map_emotion_to_traits(emotional_gist)
        
        # Apply influences with momentum
        for trait_name, influence in influences.items():
            if trait_name in self.personality.traits:
                # Update momentum
                self._update_momentum(trait_name, influence, intensity)
                
                # Check if momentum exceeds threshold
                momentum = self._trait_momentum[trait_name]
                if abs(momentum) > self.config.trait_influence_threshold:
                    # Apply trait change
                    trait = self.personality.traits[trait_name]
                    change = trait.update(
                        influence=trait.value + momentum * 0.1,
                        weight=abs(momentum) * 0.05,
                    )
                    if abs(change) > 0.001:
                        changes[trait_name] = change
        
        # Update states
        self._update_states_from_emotion(emotional_gist, intensity)
        
        return changes
    
    def _map_emotion_to_traits(
        self,
        gist: EmotionalGist,
    ) -> dict[str, float]:
        """Map emotional gist to trait influence directions"""
        influences = {}
        
        # Valence affects warmth
        if gist.valence > 0.3:
            influences["warmth"] = gist.valence * 0.5
        elif gist.valence < -0.3:
            influences["warmth"] = gist.valence * 0.3
        
        # Arousal affects emotional stability (inversely)
        if gist.arousal > 0.7:
            influences["emotional_stability"] = -0.3
        elif gist.arousal < 0.3:
            influences["emotional_stability"] = 0.2
        
        # Specific affects map to specific traits
        affect_map = {
            "curiosity": {"openness": 0.4},
            "discovery": {"openness": 0.5},
            "frustration": {"assertiveness": 0.2, "emotional_stability": -0.2},
            "satisfaction": {"warmth": 0.3, "emotional_stability": 0.2},
            "tension": {"emotional_stability": -0.3},
            "relief": {"emotional_stability": 0.3},
            "confusion": {"openness": 0.2},
        }
        
        affect_influences = affect_map.get(gist.primary_affect.lower(), {})
        for trait, influence in affect_influences.items():
            influences[trait] = influences.get(trait, 0) + influence
        
        # Salience tags can also influence
        tag_map = {
            "felt_understood": {"warmth": 0.3},
            "conflict": {"assertiveness": 0.2},
            "breakthrough": {"openness": 0.4},
            "connection": {"warmth": 0.4},
        }
        
        for tag in gist.salience_tags:
            tag_lower = tag.lower()
            if tag_lower in tag_map:
                for trait, influence in tag_map[tag_lower].items():
                    influences[trait] = influences.get(trait, 0) + influence
        
        return influences
    
    def _update_momentum(
        self,
        trait_name: str,
        influence: float,
        intensity: float,
    ) -> None:
        """Update momentum for a trait"""
        current = self._trait_momentum.get(trait_name, 0)
        
        # Direction alignment
        if (influence > 0) == (current > 0):
            # Same direction - accumulate
            delta = influence * self.config.accumulation_rate * intensity
        else:
            # Opposite direction - counter with decay
            delta = influence * self.config.accumulation_rate * intensity * 0.5
        
        new_momentum = current + delta
        self._trait_momentum[trait_name] = max(
            -self.config.max_momentum,
            min(self.config.max_momentum, new_momentum)
        )
    
    def _apply_momentum_decay(self) -> None:
        """Apply time-based momentum decay"""
        now = utcnow()
        hours_elapsed = (now - self._last_update).total_seconds() / 3600
        
        if hours_elapsed < 0.1:
            return
        
        decay_factor = math.exp(-self.config.decay_rate * hours_elapsed)
        
        for trait_name in self._trait_momentum:
            self._trait_momentum[trait_name] *= decay_factor
        
        self._last_update = now
    
    def _update_states_from_emotion(
        self,
        gist: EmotionalGist,
        intensity: float,
    ) -> None:
        """Update states based on emotional experience"""
        states = self.personality.states
        
        # Energy from arousal
        if "energy" in states:
            old_val = states["energy"].value
            states["energy"].update(gist.arousal, intensity)
            self._record_transition("energy", old_val, states["energy"].value, gist.primary_affect)
        
        # Mood from valence
        if "mood" in states:
            old_val = states["mood"].value
            mood_influence = (gist.valence + 1) / 2
            states["mood"].update(mood_influence, intensity)
            self._record_transition("mood", old_val, states["mood"].value, gist.primary_affect)
        
        # Engagement from interaction
        if "engagement" in states:
            if gist.arousal > 0.5 or abs(gist.valence) > 0.5:
                old_val = states["engagement"].value
                states["engagement"].update(0.7, intensity * 0.5)
                self._record_transition("engagement", old_val, states["engagement"].value, "interaction")
    
    def _record_transition(
        self,
        state_name: str,
        from_val: float,
        to_val: float,
        trigger: str,
    ) -> None:
        """Record a state transition"""
        if abs(from_val - to_val) < 0.01:
            return
        
        momentum = self._trait_momentum.get(state_name, 0)
        
        transition = StateTransition(
            state_name=state_name,
            from_value=from_val,
            to_value=to_val,
            trigger=trigger,
            momentum_at_time=momentum,
        )
        
        self._transitions.append(transition)
        if len(self._transitions) > self._max_transitions:
            self._transitions = self._transitions[-self._max_transitions:]
    
    def get_active_signatures(
        self,
        threshold: float = 0.3,
    ) -> list[tuple[PersonalitySignature, float]]:
        """Get currently active personality signatures with their strengths"""
        snapshot = self.personality.get_snapshot()
        
        active = []
        for sig in self.signatures:
            strength = sig.calculate_strength(snapshot.traits, snapshot.states)
            if strength > threshold:
                active.append((sig, strength))
        
        # Sort by strength
        active.sort(key=lambda x: x[1], reverse=True)
        return active
    
    def get_dominant_signature(self) -> PersonalitySignature | None:
        """Get the most strongly expressed signature"""
        active = self.get_active_signatures()
        return active[0][0] if active else None
    
    def get_momentum_report(self) -> dict[str, float]:
        """Get current momentum for all traits"""
        self._apply_momentum_decay()
        return dict(self._trait_momentum)
    
    def adapt_baselines(self) -> dict[str, float]:
        """
        Adapt state baselines based on sustained values.
        
        If a state has been consistently above/below baseline,
        the baseline itself shifts.
        """
        changes = {}
        
        # Analyze recent transitions
        recent = self._transitions[-50:]  # Last 50 transitions
        
        for state_name, state in self.personality.states.items():
            relevant = [t for t in recent if t.state_name == state_name]
            
            if len(relevant) < 5:
                continue
            
            # Calculate average value
            avg_value = sum(t.to_value for t in relevant) / len(relevant)
            
            # If consistently different from baseline, shift it
            diff = avg_value - state.baseline
            if abs(diff) > 0.15:
                shift = diff * self.config.baseline_shift_rate
                old_baseline = state.baseline
                state.baseline = max(0.2, min(0.8, state.baseline + shift))
                
                if abs(state.baseline - old_baseline) > 0.001:
                    changes[state_name] = state.baseline - old_baseline
        
        return changes
    
    def get_behavioral_tendencies(self) -> list[str]:
        """Get current behavioral tendencies based on personality and signatures"""
        tendencies = []
        
        # From personality snapshot
        snapshot = self.personality.get_snapshot()
        tendencies.extend(snapshot.behavioral_tendencies)
        
        # From active signatures
        active_sigs = self.get_active_signatures(threshold=0.4)
        for sig, strength in active_sigs[:2]:  # Top 2 signatures
            tendencies.append(sig.expression)
        
        return tendencies
    
    def simulate_interaction_outcome(
        self,
        success: float,
        emotional_intensity: float,
        topics_discussed: list[str],
    ) -> dict[str, Any]:
        """
        Simulate the effect of an interaction on personality.
        
        Args:
            success: How successful was the interaction (0-1)
            emotional_intensity: How emotionally intense (0-1)
            topics_discussed: Topics that came up
            
        Returns:
            Dict with personality changes and new state
        """
        # Create a pseudo emotional gist
        gist = EmotionalGist(
            primary_affect="satisfaction" if success > 0.6 else "neutral",
            valence=(success - 0.5) * 2,  # Map 0-1 to -1,1
            arousal=emotional_intensity,
            salience_tags=["interaction"],
            essence=f"Interaction with {success:.0%} success",
            actors=["user", "assistant"],
            topic_anchors=topics_discussed[:3],
        )
        
        # Process experience
        trait_changes = self.process_experience(gist, intensity=emotional_intensity)
        
        # Get new state
        new_snapshot = self.personality.get_snapshot()
        active_sigs = self.get_active_signatures()
        
        return {
            "trait_changes": trait_changes,
            "current_state": {
                "dominant_affect": new_snapshot.dominant_affect,
                "tendencies": new_snapshot.behavioral_tendencies,
            },
            "active_signatures": [(s.name, strength) for s, strength in active_sigs],
            "momentum": self.get_momentum_report(),
        }
