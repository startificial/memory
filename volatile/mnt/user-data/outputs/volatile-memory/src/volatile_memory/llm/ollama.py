"""Ollama backend adapter for local LLM and embeddings"""

import json
import os
import re
from typing import Any

from .base import LLMBackend, EmbeddingBackend, LLMResponse


class OllamaBackend(LLMBackend):
    """Ollama backend for local model inference"""
    
    def __init__(
        self,
        model: str = "llama3.2",
        host: str | None = None,
    ):
        try:
            import ollama
        except ImportError:
            raise ImportError("Ollama package required. Install with: pip install ollama")
        
        self.model = model
        self.host = host or os.getenv("OLLAMA_HOST", "http://localhost:11434")
        
        # Initialize client
        import ollama as ollama_module
        self._ollama = ollama_module
        
        # Set host if custom
        if host:
            self._client = ollama_module.Client(host=host)
        else:
            self._client = ollama_module.Client()
    
    def complete(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs
    ) -> LLMResponse:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        
        options = {
            "temperature": temperature,
            "num_predict": max_tokens,
        }
        
        # Add additional options
        for key in ["top_p", "top_k", "repeat_penalty", "seed"]:
            if key in kwargs:
                options[key] = kwargs[key]
        
        response = self._client.chat(
            model=self.model,
            messages=messages,
            options=options,
        )
        
        return LLMResponse(
            content=response["message"]["content"],
            model=self.model,
            usage={
                "input_tokens": response.get("prompt_eval_count", 0),
                "output_tokens": response.get("eval_count", 0),
            },
            raw_response=response
        )
    
    def complete_json(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        **kwargs
    ) -> dict:
        # Add JSON instruction to system prompt
        json_system = (system or "") + """

IMPORTANT: Respond with valid JSON only.
- No markdown code blocks
- No explanation before or after the JSON
- Start directly with { and end with }
- Ensure all strings are properly quoted
- Ensure all brackets are balanced"""
        
        response = self.complete(
            prompt,
            system=json_system.strip(),
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
        
        content = response.content.strip()
        
        # Clean up potential markdown code blocks
        if "```" in content:
            # Extract content between code blocks
            match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', content, re.DOTALL)
            if match:
                content = match.group(1).strip()
        
        # Try to find JSON if there's surrounding text
        if not content.startswith("{") and not content.startswith("["):
            # Find first { and last }
            start = content.find("{")
            end = content.rfind("}")
            if start != -1 and end != -1:
                content = content[start:end + 1]
        
        # Clean up common issues with local models
        # Remove trailing commas before } or ]
        content = re.sub(r',\s*([}\]])', r'\1', content)
        
        # Try parsing
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            # Try to repair common issues
            # Sometimes models include comments
            content = re.sub(r'//.*?\n', '\n', content)
            content = re.sub(r'/\*.*?\*/', '', content, flags=re.DOTALL)
            return json.loads(content)
    
    def generate_stream(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs
    ):
        """Stream completion tokens (Ollama-specific feature)"""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        
        options = {
            "temperature": temperature,
            "num_predict": max_tokens,
        }
        
        stream = self._client.chat(
            model=self.model,
            messages=messages,
            options=options,
            stream=True,
        )
        
        for chunk in stream:
            yield chunk["message"]["content"]


class OllamaEmbedding(EmbeddingBackend):
    """Ollama backend for local embedding generation"""
    
    # Common embedding model dimensions
    DIMENSIONS = {
        "nomic-embed-text": 768,
        "mxbai-embed-large": 1024,
        "all-minilm": 384,
        "snowflake-arctic-embed": 1024,
    }
    
    def __init__(
        self,
        model: str = "nomic-embed-text",
        host: str | None = None,
    ):
        try:
            import ollama
        except ImportError:
            raise ImportError("Ollama package required. Install with: pip install ollama")
        
        self.model = model
        self.host = host or os.getenv("OLLAMA_HOST", "http://localhost:11434")
        
        # Initialize client
        if host:
            self._client = ollama.Client(host=host)
        else:
            self._client = ollama.Client()
        
        # Get dimension (will be determined on first embed if not known)
        self._dimension = self.DIMENSIONS.get(model)
    
    @property
    def dimension(self) -> int:
        if self._dimension is None:
            # Determine dimension by embedding a test string
            test_embedding = self.embed("test")
            self._dimension = len(test_embedding)
        return self._dimension
    
    def embed(self, text: str) -> list[float]:
        response = self._client.embeddings(
            model=self.model,
            prompt=text,
        )
        embedding = response["embedding"]
        
        # Cache dimension on first call
        if self._dimension is None:
            self._dimension = len(embedding)
        
        return embedding
    
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        # Ollama doesn't have native batch embedding, so we loop
        # Could be parallelized but keeping it simple
        return [self.embed(text) for text in texts]
