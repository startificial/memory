"""
LangChain Integration

Provides LangChain-compatible memory and retriever classes.
"""

from typing import Any, Dict, List, Optional, Sequence
from uuid import UUID

from ..core.types import MemoryUnit, RecallContext, Interaction, utcnow
from ..storage.base import MemoryStorage
from ..llm.base import LLMBackend, EmbeddingBackend
from .base import MemoryMiddleware, MiddlewareConfig, RetrievalResult


class LangChainMemory(MemoryMiddleware):
    """
    LangChain-compatible memory class.
    
    Can be used as a drop-in replacement for LangChain's memory classes.
    
    Usage:
        from volatile_memory.integrations import LangChainMemory
        from volatile_memory.storage import create_storage
        from volatile_memory.llm import create_llm_backend, create_embedding_backend
        
        storage = create_storage("sqlite:./memory.db")
        llm = create_llm_backend("openai")
        embedder = create_embedding_backend("openai")
        
        memory = LangChainMemory(storage, llm, embedder)
        
        # Use with LangChain
        chain = ConversationChain(llm=chat_model, memory=memory)
    """
    
    # LangChain memory interface attributes
    memory_key: str = "history"
    input_key: str = "input"
    output_key: str = "output"
    return_messages: bool = False
    
    def __init__(
        self,
        storage: MemoryStorage,
        llm: LLMBackend,
        embedder: EmbeddingBackend,
        config: MiddlewareConfig | None = None,
        personality=None,
        memory_key: str = "history",
        input_key: str = "input",
        output_key: str = "output",
        return_messages: bool = False,
    ):
        super().__init__(storage, llm, embedder, config, personality)
        self.memory_key = memory_key
        self.input_key = input_key
        self.output_key = output_key
        self.return_messages = return_messages
        
        # Track current conversation
        self._current_input: str = ""
    
    @property
    def memory_variables(self) -> List[str]:
        """LangChain interface: Return memory variables"""
        return [self.memory_key]
    
    def load_memory_variables(
        self,
        inputs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        LangChain interface: Load memory variables for the current input.
        
        This retrieves relevant memories based on the input and formats
        them for injection into the prompt.
        """
        # Get the input text
        input_text = inputs.get(self.input_key, "")
        self._current_input = input_text
        
        if not input_text:
            return {self.memory_key: "" if not self.return_messages else []}
        
        # Retrieve relevant memories
        result = self.retrieve_memories(input_text)
        
        if self.return_messages:
            # Return as message format
            messages = self._format_as_messages(result)
            return {self.memory_key: messages}
        else:
            # Return as string
            context = self._format_as_string(result)
            return {self.memory_key: context}
    
    def save_context(
        self,
        inputs: Dict[str, Any],
        outputs: Dict[str, Any],
    ) -> None:
        """
        LangChain interface: Save context from this conversation turn.
        
        This encodes the interaction as a memory.
        """
        input_text = inputs.get(self.input_key, self._current_input)
        output_text = outputs.get(self.output_key, "")
        
        if input_text or output_text:
            self.encode_interaction(
                user_message=input_text,
                assistant_response=output_text,
            )
    
    def clear(self) -> None:
        """LangChain interface: Clear memory state"""
        # Clear working memory but keep long-term
        self.storage.clear_working_memory()
        self.encoding_engine.clear_recent_context()
        self._current_input = ""
    
    def _format_as_string(self, result: RetrievalResult) -> str:
        """Format retrieval result as string"""
        if not result.memories:
            return ""
        
        parts = ["Relevant context from past interactions:"]
        
        for memory in result.memories:
            # Use summary or gist
            content = memory.content.summary or memory.content.emotional_gist.essence
            parts.append(f"• {content}")
        
        # Add personality context if enabled
        if self.config.use_personality:
            snapshot = self.personality.get_snapshot()
            parts.append(f"\nCurrent state: {snapshot.dominant_affect}")
        
        return "\n".join(parts)
    
    def _format_as_messages(self, result: RetrievalResult) -> List[Dict[str, str]]:
        """Format retrieval result as messages"""
        messages = []
        
        if result.memories:
            # Add system message with context
            context = self._format_as_string(result)
            messages.append({
                "role": "system",
                "content": f"Memory context:\n{context}",
            })
        
        return messages
    
    def wrap_chain(self, chain):
        """
        Wrap a LangChain chain with memory.
        
        Usage:
            chain = memory.wrap_chain(existing_chain)
        """
        try:
            from langchain.chains.base import Chain
            from langchain.memory.chat_memory import BaseChatMemory
        except ImportError:
            raise ImportError("LangChain required. Install with: pip install langchain")
        
        # Set this as the memory
        if hasattr(chain, 'memory'):
            chain.memory = self
        
        return chain
    
    def create_memory_chain(self, base_llm):
        """
        Create a conversation chain with volatile memory.
        
        Usage:
            chain = memory.create_memory_chain(chat_model)
        """
        try:
            from langchain.chains import ConversationChain
        except ImportError:
            raise ImportError("LangChain required. Install with: pip install langchain")
        
        return ConversationChain(
            llm=base_llm,
            memory=self,
            verbose=False,
        )


class VolatileMemoryRetriever:
    """
    LangChain-compatible retriever for volatile memory.
    
    Can be used with RetrievalQA chains and other retrieval-based chains.
    
    Usage:
        retriever = VolatileMemoryRetriever(storage, embedder)
        
        # Use with LangChain
        qa = RetrievalQA.from_chain_type(
            llm=chat_model,
            retriever=retriever,
        )
    """
    
    def __init__(
        self,
        storage: MemoryStorage,
        embedder: EmbeddingBackend,
        k: int = 4,
        similarity_threshold: float = 0.5,
        include_associations: bool = True,
    ):
        self.storage = storage
        self.embedder = embedder
        self.k = k
        self.similarity_threshold = similarity_threshold
        self.include_associations = include_associations
    
    def get_relevant_documents(
        self,
        query: str,
    ) -> List[Any]:
        """
        LangChain Retriever interface: Get relevant documents.
        
        Returns Document objects for compatibility with LangChain.
        """
        try:
            from langchain.schema import Document
        except ImportError:
            # Create a simple Document class if LangChain not installed
            class Document:
                def __init__(self, page_content: str, metadata: dict = None):
                    self.page_content = page_content
                    self.metadata = metadata or {}
        
        # Generate query embedding
        query_embedding = self.embedder.embed(query)
        
        # Search for similar memories
        memories = self.storage.similarity_search(
            embedding=query_embedding,
            limit=self.k,
            threshold=self.similarity_threshold,
        )
        
        # Get associations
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
                        if len(memories) >= self.k * 2:
                            break
        
        # Convert to Documents
        documents = []
        for memory in memories[:self.k]:
            # Use summary or gist as content
            content = memory.content.summary or memory.content.emotional_gist.essence
            
            metadata = {
                "memory_id": str(memory.id),
                "created_at": memory.created_at.isoformat(),
                "strength": memory.strength,
                "recall_count": memory.recall_count,
                "emotional_affect": memory.content.emotional_gist.primary_affect,
                "valence": memory.content.emotional_gist.valence,
            }
            
            documents.append(Document(
                page_content=content,
                metadata=metadata,
            ))
        
        return documents
    
    async def aget_relevant_documents(
        self,
        query: str,
    ) -> List[Any]:
        """Async version of get_relevant_documents"""
        # For now, just call sync version
        # Could be made truly async with async storage backend
        return self.get_relevant_documents(query)
    
    def as_retriever(self, **kwargs):
        """Return self for LangChain compatibility"""
        return self


def create_langchain_memory(
    connection_string: str,
    llm_provider: str = "openai",
    embedding_provider: str = "openai",
    **kwargs,
) -> LangChainMemory:
    """
    Convenience function to create LangChain memory.
    
    Args:
        connection_string: Storage connection string
        llm_provider: LLM provider name
        embedding_provider: Embedding provider name
        **kwargs: Additional config options
        
    Returns:
        Configured LangChainMemory instance
    """
    from ..storage import create_storage
    from ..llm import create_llm_backend, create_embedding_backend
    
    storage = create_storage(connection_string)
    llm = create_llm_backend(llm_provider)
    embedder = create_embedding_backend(embedding_provider)
    
    config = MiddlewareConfig(**kwargs) if kwargs else None
    
    return LangChainMemory(
        storage=storage,
        llm=llm,
        embedder=embedder,
        config=config,
    )
