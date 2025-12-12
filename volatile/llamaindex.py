"""
LlamaIndex Integration

Provides LlamaIndex-compatible memory and index classes for volatile memory.
"""

from typing import Any, Dict, List, Optional, Sequence
from uuid import UUID

from ..core.types import MemoryUnit, RecallContext, Interaction, utcnow
from ..storage.base import MemoryStorage
from ..llm.base import LLMBackend, EmbeddingBackend
from .base import MemoryMiddleware, MiddlewareConfig, RetrievalResult


class LlamaIndexMemory(MemoryMiddleware):
    """
    LlamaIndex-compatible memory class.

    Integrates volatile memory with LlamaIndex chat engines and agents.

    Usage:
        from volatile_memory.integrations import LlamaIndexMemory
        from volatile_memory.storage import create_storage
        from volatile_memory.llm import create_llm_backend, create_embedding_backend

        storage = create_storage("sqlite:./memory.db")
        llm = create_llm_backend("openai")
        embedder = create_embedding_backend("openai")

        memory = LlamaIndexMemory(storage, llm, embedder)

        # Use with LlamaIndex
        chat_engine = index.as_chat_engine(
            memory=memory.as_chat_memory(),
        )
    """

    def __init__(
        self,
        storage: MemoryStorage,
        llm: LLMBackend,
        embedder: EmbeddingBackend,
        config: MiddlewareConfig | None = None,
        personality=None,
    ):
        super().__init__(storage, llm, embedder, config, personality)

        # Track conversation history for chat memory interface
        self._chat_history: List[Dict[str, str]] = []

    def put(self, message: str, role: str = "user") -> None:
        """
        LlamaIndex ChatMemory interface: Add a message to memory.

        Args:
            message: The message content
            role: Role of the speaker ('user' or 'assistant')
        """
        self._chat_history.append({"role": role, "content": message})

        # If we have a complete exchange, encode it
        if len(self._chat_history) >= 2:
            last_two = self._chat_history[-2:]
            if last_two[0]["role"] == "user" and last_two[1]["role"] == "assistant":
                self.encode_interaction(
                    user_message=last_two[0]["content"],
                    assistant_response=last_two[1]["content"],
                )

    def get(self, input: Optional[str] = None) -> str:
        """
        LlamaIndex ChatMemory interface: Get relevant context.

        Args:
            input: Optional query to retrieve relevant memories

        Returns:
            Context string with relevant memories
        """
        if input:
            result = self.retrieve_memories(input)
            return self._format_context(result)

        # Return recent chat history if no query
        return self._format_chat_history()

    def get_all(self) -> List[Dict[str, str]]:
        """
        LlamaIndex ChatMemory interface: Get all chat history.

        Returns:
            List of message dictionaries
        """
        return list(self._chat_history)

    def reset(self) -> None:
        """LlamaIndex ChatMemory interface: Reset memory state"""
        self._chat_history.clear()
        self.encoding_engine.clear_recent_context()

    def set(self, messages: List[Dict[str, str]]) -> None:
        """
        LlamaIndex ChatMemory interface: Set chat history directly.

        Args:
            messages: List of message dictionaries with 'role' and 'content'
        """
        self._chat_history = list(messages)

    def _format_context(self, result: RetrievalResult) -> str:
        """Format retrieval result as context string"""
        if not result.memories:
            return ""

        parts = ["Relevant past context:"]
        for memory in result.memories:
            content = memory.content.summary or memory.content.emotional_gist.essence
            parts.append(f"• {content}")

        if self.config.use_personality:
            snapshot = self.personality.get_snapshot()
            parts.append(f"\nCurrent disposition: {snapshot.dominant_affect}")

        return "\n".join(parts)

    def _format_chat_history(self, max_messages: int = 10) -> str:
        """Format recent chat history as string"""
        recent = self._chat_history[-max_messages:]

        parts = []
        for msg in recent:
            role = msg["role"].capitalize()
            parts.append(f"{role}: {msg['content']}")

        return "\n".join(parts)

    def as_chat_memory(self):
        """
        Return self as a chat memory interface for LlamaIndex.

        Usage:
            chat_engine = index.as_chat_engine(
                memory=memory.as_chat_memory(),
            )
        """
        return self

    def wrap_chain(self, chain):
        """Wrap a LlamaIndex query engine with memory context"""
        # For LlamaIndex, we typically wrap query engines differently
        # Return a wrapper that injects memory context
        return VolatileQueryEngineWrapper(chain, self)

    def create_memory_chain(self, base_llm):
        """
        Create a LlamaIndex chat engine with volatile memory.

        This requires an index to be provided externally.
        """
        raise NotImplementedError(
            "LlamaIndex requires an index. Use as_chat_memory() with an existing index, "
            "or create a VolatileMemoryIndex directly."
        )


class VolatileQueryEngineWrapper:
    """
    Wraps a LlamaIndex query engine to inject memory context.
    """

    def __init__(
        self,
        query_engine,
        memory: LlamaIndexMemory,
    ):
        self._query_engine = query_engine
        self._memory = memory

    def query(self, query_str: str, **kwargs) -> Any:
        """
        Query with memory context injection.

        Args:
            query_str: The query string
            **kwargs: Additional arguments for the query engine

        Returns:
            Query engine response
        """
        # Retrieve relevant memories
        result = self._memory.retrieve_memories(query_str)

        # Build enhanced query with context
        if result.memories:
            context = self._memory._format_context(result)
            enhanced_query = f"{context}\n\nCurrent query: {query_str}"
        else:
            enhanced_query = query_str

        # Execute query
        response = self._query_engine.query(enhanced_query, **kwargs)

        # Record this as an interaction if we have a response
        if hasattr(response, 'response') and response.response:
            self._memory.put(query_str, role="user")
            self._memory.put(str(response.response), role="assistant")

        return response

    async def aquery(self, query_str: str, **kwargs) -> Any:
        """Async version of query"""
        # For now, call sync version - could be made truly async
        return self.query(query_str, **kwargs)


class VolatileMemoryIndex:
    """
    LlamaIndex-compatible index that uses volatile memory as the data source.

    This allows using volatile memory directly as an index for RAG.

    Usage:
        from volatile_memory.integrations import VolatileMemoryIndex

        index = VolatileMemoryIndex(storage, embedder)

        # Use as retriever
        retriever = index.as_retriever(similarity_top_k=5)

        # Or create query engine
        query_engine = index.as_query_engine(llm=llm)
    """

    def __init__(
        self,
        storage: MemoryStorage,
        embedder: EmbeddingBackend,
        similarity_top_k: int = 4,
        similarity_threshold: float = 0.5,
        include_associations: bool = True,
    ):
        self.storage = storage
        self.embedder = embedder
        self.similarity_top_k = similarity_top_k
        self.similarity_threshold = similarity_threshold
        self.include_associations = include_associations

    def as_retriever(
        self,
        similarity_top_k: int | None = None,
        **kwargs,
    ):
        """
        Create a LlamaIndex-compatible retriever.

        Args:
            similarity_top_k: Number of results to return
            **kwargs: Additional configuration

        Returns:
            VolatileMemoryRetriever instance
        """
        return VolatileMemoryRetriever(
            storage=self.storage,
            embedder=self.embedder,
            similarity_top_k=similarity_top_k or self.similarity_top_k,
            similarity_threshold=self.similarity_threshold,
            include_associations=self.include_associations,
        )

    def as_query_engine(
        self,
        llm=None,
        similarity_top_k: int | None = None,
        **kwargs,
    ):
        """
        Create a LlamaIndex-compatible query engine.

        Args:
            llm: LlamaIndex LLM to use for synthesis
            similarity_top_k: Number of results to retrieve
            **kwargs: Additional configuration

        Returns:
            Query engine instance
        """
        try:
            from llama_index.core.query_engine import RetrieverQueryEngine
            from llama_index.core.response_synthesizers import get_response_synthesizer
        except ImportError:
            raise ImportError(
                "LlamaIndex required. Install with: pip install llama-index"
            )

        retriever = self.as_retriever(similarity_top_k=similarity_top_k)

        synthesizer_kwargs = {}
        if llm:
            synthesizer_kwargs["llm"] = llm

        response_synthesizer = get_response_synthesizer(**synthesizer_kwargs)

        return RetrieverQueryEngine(
            retriever=retriever,
            response_synthesizer=response_synthesizer,
        )

    def as_chat_engine(
        self,
        llm=None,
        memory: LlamaIndexMemory | None = None,
        **kwargs,
    ):
        """
        Create a LlamaIndex-compatible chat engine.

        Args:
            llm: LlamaIndex LLM to use
            memory: Optional volatile memory for chat history
            **kwargs: Additional configuration

        Returns:
            Chat engine instance
        """
        try:
            from llama_index.core.chat_engine import CondenseQuestionChatEngine
        except ImportError:
            raise ImportError(
                "LlamaIndex required. Install with: pip install llama-index"
            )

        query_engine = self.as_query_engine(llm=llm, **kwargs)

        chat_engine_kwargs = {"query_engine": query_engine}
        if llm:
            chat_engine_kwargs["llm"] = llm
        if memory:
            chat_engine_kwargs["memory"] = memory.as_chat_memory()

        return CondenseQuestionChatEngine.from_defaults(**chat_engine_kwargs)


class VolatileMemoryRetriever:
    """
    LlamaIndex-compatible retriever for volatile memory.

    Implements the LlamaIndex BaseRetriever interface.

    Usage:
        retriever = VolatileMemoryRetriever(storage, embedder)

        # Use with LlamaIndex
        query_engine = RetrieverQueryEngine.from_args(retriever)
    """

    def __init__(
        self,
        storage: MemoryStorage,
        embedder: EmbeddingBackend,
        similarity_top_k: int = 4,
        similarity_threshold: float = 0.5,
        include_associations: bool = True,
    ):
        self.storage = storage
        self.embedder = embedder
        self.similarity_top_k = similarity_top_k
        self.similarity_threshold = similarity_threshold
        self.include_associations = include_associations

    def _retrieve(self, query_str: str) -> List[Any]:
        """
        Internal retrieve method.

        Args:
            query_str: Query string

        Returns:
            List of NodeWithScore objects
        """
        try:
            from llama_index.core.schema import NodeWithScore, TextNode
        except ImportError:
            # Create simple fallback classes
            class TextNode:
                def __init__(self, text: str, metadata: dict = None, id_: str = None):
                    self.text = text
                    self.metadata = metadata or {}
                    self.id_ = id_

            class NodeWithScore:
                def __init__(self, node, score: float):
                    self.node = node
                    self.score = score

        # Generate query embedding
        query_embedding = self.embedder.embed(query_str)

        # Search for similar memories
        memories = self.storage.similarity_search(
            embedding=query_embedding,
            limit=self.similarity_top_k,
            threshold=self.similarity_threshold,
        )

        # Get associations if enabled
        if self.include_associations and memories:
            for memory in list(memories)[:2]:
                assocs = self.storage.get_associated_memories(
                    memory.id,
                    max_hops=1,
                    min_strength=0.3,
                )
                for assoc_memory in assocs:
                    if assoc_memory.id not in [m.id for m in memories]:
                        memories.append(assoc_memory)
                        if len(memories) >= self.similarity_top_k * 2:
                            break

        # Convert to LlamaIndex nodes
        nodes_with_scores = []
        for i, memory in enumerate(memories[:self.similarity_top_k]):
            # Use summary or gist as text
            text = memory.content.summary or memory.content.emotional_gist.essence

            # Include raw text if available
            if memory.content.raw_text:
                text = f"{text}\n\nDetails: {memory.content.raw_text}"

            metadata = {
                "memory_id": str(memory.id),
                "created_at": memory.created_at.isoformat(),
                "strength": memory.strength,
                "recall_count": memory.recall_count,
                "emotional_affect": memory.content.emotional_gist.primary_affect,
                "valence": memory.content.emotional_gist.valence,
                "arousal": memory.content.emotional_gist.arousal,
                "granularity": memory.granularity.value,
                "is_consolidated": memory.is_consolidated,
            }

            node = TextNode(
                text=text,
                metadata=metadata,
                id_=str(memory.id),
            )

            # Estimate score based on position (if not provided by similarity search)
            score = 1.0 - (i * 0.1)  # Decreasing score

            nodes_with_scores.append(NodeWithScore(node=node, score=score))

        return nodes_with_scores

    def retrieve(self, query_str: str) -> List[Any]:
        """
        LlamaIndex Retriever interface: Retrieve relevant nodes.

        Args:
            query_str: The query string

        Returns:
            List of NodeWithScore objects
        """
        return self._retrieve(query_str)

    async def aretrieve(self, query_str: str) -> List[Any]:
        """Async version of retrieve"""
        # For now, call sync version
        return self._retrieve(query_str)


def create_llamaindex_memory(
    connection_string: str,
    llm_provider: str = "openai",
    embedding_provider: str = "openai",
    **kwargs,
) -> LlamaIndexMemory:
    """
    Convenience function to create LlamaIndex memory.

    Args:
        connection_string: Storage connection string
        llm_provider: LLM provider name
        embedding_provider: Embedding provider name
        **kwargs: Additional config options

    Returns:
        Configured LlamaIndexMemory instance
    """
    from ..storage import create_storage
    from ..llm import create_llm_backend, create_embedding_backend

    storage = create_storage(connection_string)
    llm = create_llm_backend(llm_provider)
    embedder = create_embedding_backend(embedding_provider)

    config = MiddlewareConfig(**kwargs) if kwargs else None

    return LlamaIndexMemory(
        storage=storage,
        llm=llm,
        embedder=embedder,
        config=config,
    )


def create_llamaindex_index(
    connection_string: str,
    embedding_provider: str = "openai",
    **kwargs,
) -> VolatileMemoryIndex:
    """
    Convenience function to create a LlamaIndex-compatible index.

    Args:
        connection_string: Storage connection string
        embedding_provider: Embedding provider name
        **kwargs: Additional configuration

    Returns:
        Configured VolatileMemoryIndex instance
    """
    from ..storage import create_storage
    from ..llm import create_embedding_backend

    storage = create_storage(connection_string)
    embedder = create_embedding_backend(embedding_provider)

    return VolatileMemoryIndex(
        storage=storage,
        embedder=embedder,
        **kwargs,
    )
