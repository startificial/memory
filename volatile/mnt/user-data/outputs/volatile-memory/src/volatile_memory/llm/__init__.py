"""LLM backend adapters for volatile memory"""

from .base import LLMBackend, EmbeddingBackend, LLMResponse
from .openai import OpenAIBackend, OpenAIEmbedding
from .anthropic import AnthropicBackend
from .ollama import OllamaBackend, OllamaEmbedding

__all__ = [
    "LLMBackend",
    "EmbeddingBackend", 
    "LLMResponse",
    "OpenAIBackend",
    "OpenAIEmbedding",
    "AnthropicBackend",
    "OllamaBackend",
    "OllamaEmbedding",
]


def create_llm_backend(provider: str, **kwargs) -> LLMBackend:
    """Factory function for LLM backends"""
    providers = {
        "openai": OpenAIBackend,
        "anthropic": AnthropicBackend,
        "ollama": OllamaBackend,
    }
    if provider not in providers:
        raise ValueError(f"Unknown provider: {provider}. Available: {list(providers.keys())}")
    return providers[provider](**kwargs)


def create_embedding_backend(provider: str, **kwargs) -> EmbeddingBackend:
    """Factory function for embedding backends"""
    providers = {
        "openai": OpenAIEmbedding,
        "ollama": OllamaEmbedding,
    }
    if provider not in providers:
        raise ValueError(f"Unknown provider: {provider}. Available: {list(providers.keys())}")
    return providers[provider](**kwargs)
