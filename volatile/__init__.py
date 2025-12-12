"""
Volatile Memory - Human-like memory for AI agents

Basic usage:
    from volatile_memory import create_storage
    from volatile_memory.core import MemoryUnit, MemoryContent, EmotionalGist
    
    storage = create_storage("sqlite:./memory.db")
    # ... create and store memories
    
For more details, see: https://github.com/yourusername/volatile-memory
"""

__version__ = "0.1.0"

from .storage import create_storage, StorageBackend, DecayConfig
from .core import (
    Granularity,
    ConsolidationLevel,
    AssociationType,
    EmotionalGist,
    MemoryContent,
    MemoryUnit,
    Association,
    Interaction,
    RecallContext,
    RecallEvent,
    ContaminationReport,
    ConsolidationReport,
)

__all__ = [
    # Version
    "__version__",
    # Storage
    "create_storage",
    "StorageBackend",
    "DecayConfig",
    # Core types
    "Granularity",
    "ConsolidationLevel",
    "AssociationType",
    "EmotionalGist",
    "MemoryContent",
    "MemoryUnit",
    "Association",
    "Interaction",
    "RecallContext",
    "RecallEvent",
    "ContaminationReport",
    "ConsolidationReport",
]
