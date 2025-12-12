"""Personality system - emergent personality from accumulated experience"""

from .core import PersonalitySystem, Trait, State, PersonalitySnapshot
from .dynamics import PersonalityDynamics, MomentumConfig

__all__ = [
    "PersonalitySystem",
    "Trait",
    "State", 
    "PersonalitySnapshot",
    "PersonalityDynamics",
    "MomentumConfig",
]
