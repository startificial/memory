"""Abstract base classes for LLM and embedding backends"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LLMResponse:
    """Response from an LLM completion"""
    content: str
    model: str
    usage: dict[str, int] = field(default_factory=dict)
    raw_response: Any = None
    
    @property
    def input_tokens(self) -> int:
        return self.usage.get("input_tokens", 0)
    
    @property
    def output_tokens(self) -> int:
        return self.usage.get("output_tokens", 0)


class LLMBackend(ABC):
    """Abstract interface for LLM completion backends"""
    
    @abstractmethod
    def complete(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs
    ) -> LLMResponse:
        """Generate a completion"""
        pass
    
    @abstractmethod
    def complete_json(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        **kwargs
    ) -> dict:
        """Generate a completion and parse as JSON"""
        pass
    
    def extract_gist(
        self,
        text: str,
        context: str | None = None,
        temperature: float = 0.3
    ) -> dict:
        """Extract emotional gist from text using structured output"""
        system = """You are an expert at analyzing emotional content and extracting the essential feeling of conversations.
        
Your task is to identify the irreducible emotional core - what someone would remember feeling even after forgetting all the details.

Always respond with valid JSON."""

        prompt = f"""Analyze this text and extract its emotional gist.

Text to analyze:
{text}

{f"Additional context: {context}" if context else ""}

Respond with JSON in this exact format:
{{
    "primary_affect": "the dominant emotional tone (e.g., warmth, tension, curiosity, frustration, relief)",
    "valence": <float from -1 (very negative) to 1 (very positive)>,
    "arousal": <float from 0 (calm/low energy) to 1 (intense/high energy)>,
    "salience_tags": ["list", "of", "emotional", "markers"],
    "essence": "A 1-2 sentence summary of the emotional core - what would be remembered even if all details were forgotten",
    "actors": ["list of people/entities involved"],
    "topic_anchors": ["key", "themes", "discussed"]
}}"""

        return self.complete_json(prompt, system=system, temperature=temperature)
    
    def generate_summary(
        self,
        text: str,
        max_length: int = 100,
        preserve_emotion: bool = True,
        temperature: float = 0.3
    ) -> str:
        """Generate a summary preserving emotional tone"""
        emotion_instruction = """
Preserve the emotional tone and feeling of the original. 
The summary should evoke the same emotional response as the full text.""" if preserve_emotion else ""

        system = f"""You are an expert summarizer. Create concise summaries that capture the essence of conversations.
{emotion_instruction}
Respond with ONLY the summary, no preamble or explanation."""

        prompt = f"""Summarize this text in approximately {max_length} words:

{text}"""

        response = self.complete(prompt, system=system, temperature=temperature, max_tokens=max_length * 2)
        return response.content.strip()
    
    def detect_topics(self, text: str, max_topics: int = 5) -> list[str]:
        """Extract main topics from text"""
        system = """You extract the main topics discussed in text. Respond with JSON only."""
        
        prompt = f"""Extract the {max_topics} most important topics from this text.

Text:
{text}

Respond with JSON: {{"topics": ["topic1", "topic2", ...]}}"""

        result = self.complete_json(prompt, system=system)
        return result.get("topics", [])[:max_topics]
    
    def analyze_sentiment(self, text: str) -> dict[str, float]:
        """Analyze sentiment of text"""
        system = """You analyze the emotional sentiment of text. Respond with JSON only."""
        
        prompt = f"""Analyze the emotional sentiment of this text.

Text:
{text}

Respond with JSON:
{{
    "valence": <float from -1 (negative) to 1 (positive)>,
    "arousal": <float from 0 (calm) to 1 (intense)>,
    "confidence": <float from 0 to 1>
}}"""

        return self.complete_json(prompt, system=system)


class EmbeddingBackend(ABC):
    """Abstract interface for embedding generation"""
    
    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the embedding dimension"""
        pass
    
    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """Generate embedding for a single text"""
        pass
    
    @abstractmethod
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts"""
        pass
    
    def embed_with_prefix(self, text: str, prefix: str = "") -> list[float]:
        """Embed text with optional prefix for retrieval optimization"""
        if prefix:
            text = f"{prefix}: {text}"
        return self.embed(text)


class MockLLMBackend(LLMBackend):
    """Mock backend for testing without API calls"""
    
    def __init__(self, responses: dict[str, str] | None = None):
        self.responses = responses or {}
        self.calls: list[dict] = []
    
    def complete(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs
    ) -> LLMResponse:
        self.calls.append({
            "prompt": prompt,
            "system": system,
            "temperature": temperature,
            "max_tokens": max_tokens,
            **kwargs
        })
        
        # Check for matching response
        for key, response in self.responses.items():
            if key in prompt:
                return LLMResponse(content=response, model="mock")
        
        # Default response
        return LLMResponse(
            content="Mock response for testing",
            model="mock",
            usage={"input_tokens": len(prompt) // 4, "output_tokens": 10}
        )
    
    def complete_json(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        **kwargs
    ) -> dict:
        import json
        
        self.calls.append({
            "prompt": prompt,
            "system": system,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "json_mode": True,
            **kwargs
        })
        
        # Return mock gist if extracting gist
        if "emotional gist" in prompt.lower():
            return {
                "primary_affect": "neutral",
                "valence": 0.0,
                "arousal": 0.5,
                "salience_tags": ["test"],
                "essence": "Mock emotional essence for testing",
                "actors": ["user", "assistant"],
                "topic_anchors": ["testing"]
            }
        
        # Return mock topics
        if "topics" in prompt.lower():
            return {"topics": ["topic1", "topic2", "topic3"]}
        
        # Return mock sentiment
        if "sentiment" in prompt.lower():
            return {"valence": 0.0, "arousal": 0.5, "confidence": 0.8}
        
        return {}


class MockEmbeddingBackend(EmbeddingBackend):
    """Mock embedding backend for testing"""
    
    def __init__(self, dim: int = 1536):
        self._dimension = dim
        self.calls: list[str] = []
    
    @property
    def dimension(self) -> int:
        return self._dimension
    
    def embed(self, text: str) -> list[float]:
        import hashlib
        self.calls.append(text)
        
        # Generate deterministic pseudo-random embedding from text hash
        hash_bytes = hashlib.sha256(text.encode()).digest()
        
        # Expand hash to fill dimension
        result = []
        for i in range(self._dimension):
            byte_idx = i % len(hash_bytes)
            # Normalize to [-1, 1] range
            value = (hash_bytes[byte_idx] / 127.5) - 1.0
            result.append(value)
        
        # Normalize to unit vector
        import math
        magnitude = math.sqrt(sum(x * x for x in result))
        return [x / magnitude for x in result]
    
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]
