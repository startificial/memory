# Volatile Memory

**Human-like memory for AI agents** — with decay, contamination, and personality evolution.

Traditional chatbot memory is a database. Query in, facts out. But human memory doesn't work that way.

Volatile Memory models how humans actually remember:

- **Memories decay** — unused memories fade over time
- **Recall is reconstructive** — retrieving a memory changes it
- **Emotion persists** — you forget details but remember how you felt  
- **Personality emerges** — experiences shape future behavior

## Installation

```bash
# Basic installation (SQLite backend, zero dependencies)
pip install volatile-memory

# With PostgreSQL support (recommended for production)
pip install volatile-memory[postgres]

# With LLM backends
pip install volatile-memory[openai]
pip install volatile-memory[anthropic]
pip install volatile-memory[ollama]

# Everything
pip install volatile-memory[all]
```

## Quick Start

```python
from volatile_memory.storage import create_storage
from volatile_memory.core import (
    MemoryUnit, 
    MemoryContent, 
    EmotionalGist,
    Association,
    AssociationType,
    Granularity,
)

# Create storage (SQLite for development)
storage = create_storage("sqlite:./memory.db")

# Or PostgreSQL for production
# storage = create_storage("postgresql://user:pass@localhost/memories")

# Create a memory
memory = MemoryUnit.create(
    content=MemoryContent(
        raw_text="User told me about their new job at a startup",
        summary="User started new job at startup",
        emotional_gist=EmotionalGist(
            primary_affect="excitement",
            valence=0.8,
            arousal=0.7,
            salience_tags=["career_change", "new_beginning"],
            essence="They're excited but nervous about the change",
            actors=["user"],
            topic_anchors=["career", "startup"],
        ),
        embedding=your_embedding_model.embed(text),
        gist_embedding=your_embedding_model.embed(gist),
    ),
    granularity=Granularity.EXCHANGE,
)

# Save to working memory
storage.save_working(memory)

# Later: recall relevant memories
results = storage.similarity_search(
    embedding=query_embedding,
    k=5,
)

# Create associations between memories
storage.save_association(Association.create(
    source_id=memory1.id,
    target_id=memory2.id,
    association_type=AssociationType.TEMPORAL,
))

# Apply decay (run periodically)
from volatile_memory.storage import DecayConfig
storage.apply_decay(DecayConfig(
    memory_half_life_days=30,
    association_half_life_days=14,
))

# Consolidate working memory to long-term
storage.promote_to_longterm(memory.id, ConsolidationLevel.PARTIAL)

# Cleanup very weak memories
storage.cleanup_weak(min_strength=0.01)
```

## Storage Backends

### SQLite (Development/Testing)

Zero external dependencies. Great for prototyping.

```python
# In-memory (testing)
storage = create_storage("sqlite::memory:")

# File-based
storage = create_storage("sqlite:./memories.db")
```

Vector search uses `sqlite-vss` if available, falls back to brute-force otherwise.

### PostgreSQL + pgvector (Production)

Recommended for production deployments.

```python
storage = create_storage(
    "postgresql://user:pass@localhost:5432/memories",
    embedding_dim=1536  # Match your embedding model
)
```

Requires:
```bash
pip install psycopg2-binary pgvector
```

And PostgreSQL with pgvector extension:
```sql
CREATE EXTENSION vector;
```

## Core Concepts

### Memory Hierarchy

Memories exist at different granularities:

- **Conversation** — an entire chat session
- **Exchange** — a single back-and-forth
- **Semantic Unit** — a specific fact or moment

### Content Erosion

Memory content exists at multiple levels of abstraction:

```python
MemoryContent(
    raw_text="...",        # Erodes first
    summary="...",         # Erodes second  
    emotional_gist=...,    # Most durable
)
```

During consolidation, details are progressively lost while emotional essence persists.

### Consolidation Levels

- **FULL** — raw text preserved
- **PARTIAL** — fragments + summary
- **GIST_ONLY** — only emotional essence survives

### Associations

Memories connect to each other:

- **TEMPORAL** — sequential in time
- **CAUSAL** — one led to another
- **CONTEXTUAL** — shared topic/context
- **RECALL_TRIGGERED** — remembered together

### Decay

Both memories and associations decay over time:

```python
# Exponential decay: strength_new = strength_old * 0.5^(days/half_life)
storage.apply_decay(DecayConfig(
    memory_half_life_days=30,      # Memories halve in 30 days
    association_half_life_days=14, # Associations halve in 14 days
))
```

Recalling a memory reinforces it. Unused memories fade.

## Architecture

```
volatile_memory/
├── core/                 # Data structures
│   └── types.py         # MemoryUnit, Association, EmotionalGist, etc.
├── storage/             # Storage backends
│   ├── base.py          # Abstract interface
│   ├── sqlite.py        # SQLite + sqlite-vss
│   └── postgres.py      # PostgreSQL + pgvector
├── engines/             # Processing engines
│   ├── encoding.py      # Memory creation with gist extraction
│   ├── contamination.py # Recall modifies memories
│   └── consolidation.py # Working → long-term memory transfer
├── personality/         # Personality system
│   ├── core.py          # Traits and states
│   └── dynamics.py      # Momentum and signatures
├── llm/                 # LLM backend adapters
│   ├── base.py          # Abstract interfaces + mocks
│   ├── openai.py        # OpenAI (GPT-4, embeddings)
│   ├── anthropic.py     # Anthropic (Claude)
│   └── ollama.py        # Local models via Ollama
└── integrations/        # Framework integrations
    ├── base.py          # Abstract middleware
    ├── langchain.py     # LangChain memory + retriever
    └── llamaindex.py    # LlamaIndex memory + index
```

## Roadmap

- [x] Core data structures
- [x] SQLite storage backend
- [x] PostgreSQL storage backend
- [x] LLM-powered encoding engine (gist extraction, summarization)
- [x] Contamination engine (recall modifies memories)
- [x] Consolidation engine (working → long-term)
- [x] Personality system (traits + states)
- [x] LangChain integration
- [x] LlamaIndex integration

## Contributing

Contributions welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

MIT License. See [LICENSE](LICENSE) for details.
