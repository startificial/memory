"""Anthropic backend adapter for LLM completions"""

import json
import os
import re

from .base import LLMBackend, LLMResponse


class AnthropicBackend(LLMBackend):
    """Anthropic API backend for completions"""
    
    def __init__(
        self,
        api_key: str | None = None,
        model: str = "claude-sonnet-4-20250514",
        max_retries: int = 3,
    ):
        try:
            import anthropic
        except ImportError:
            raise ImportError("Anthropic package required. Install with: pip install anthropic")
        
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("Anthropic API key required. Set ANTHROPIC_API_KEY env var or pass api_key")
        
        self.model = model
        self.client = anthropic.Anthropic(api_key=self.api_key, max_retries=max_retries)
    
    def complete(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs
    ) -> LLMResponse:
        # Build request
        request_kwargs = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        
        # Anthropic requires temperature in [0, 1] range
        request_kwargs["temperature"] = min(max(temperature, 0.0), 1.0)
        
        if system:
            request_kwargs["system"] = system
        
        # Add any additional kwargs (e.g., stop_sequences)
        for key in ["stop_sequences", "top_p", "top_k"]:
            if key in kwargs:
                request_kwargs[key] = kwargs[key]
        
        response = self.client.messages.create(**request_kwargs)
        
        # Extract text content
        content = ""
        for block in response.content:
            if block.type == "text":
                content += block.text
        
        return LLMResponse(
            content=content,
            model=response.model,
            usage={
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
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

CRITICAL: Respond with valid JSON only. 
- No markdown code blocks
- No explanation before or after
- Start directly with { and end with }"""
        
        response = self.complete(
            prompt,
            system=json_system.strip(),
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
        
        content = response.content.strip()
        
        # Clean up potential markdown code blocks
        if content.startswith("```"):
            # Remove ```json or ``` prefix and ``` suffix
            content = re.sub(r'^```(?:json)?\s*\n?', '', content)
            content = re.sub(r'\n?```\s*$', '', content)
        
        # Try to extract JSON if there's surrounding text
        if not content.startswith("{") and not content.startswith("["):
            # Look for JSON object
            match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', content, re.DOTALL)
            if match:
                content = match.group()
            else:
                # Look for JSON array
                match = re.search(r'\[[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*\]', content, re.DOTALL)
                if match:
                    content = match.group()
        
        return json.loads(content)
    
    def complete_with_prefill(
        self,
        prompt: str,
        prefill: str,
        system: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs
    ) -> LLMResponse:
        """
        Complete with assistant prefill for structured output.
        
        This is an Anthropic-specific feature where you can start
        the assistant's response with specific text.
        """
        request_kwargs = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": prefill}
            ],
            "temperature": min(max(temperature, 0.0), 1.0),
        }
        
        if system:
            request_kwargs["system"] = system
        
        response = self.client.messages.create(**request_kwargs)
        
        # Extract text and prepend prefill
        content = prefill
        for block in response.content:
            if block.type == "text":
                content += block.text
        
        return LLMResponse(
            content=content,
            model=response.model,
            usage={
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            },
            raw_response=response
        )
    
    def complete_json_with_prefill(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        **kwargs
    ) -> dict:
        """Complete JSON using prefill to ensure valid JSON start"""
        response = self.complete_with_prefill(
            prompt,
            prefill="{",
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
        
        content = response.content.strip()
        
        # Ensure it ends with }
        if not content.endswith("}"):
            content = content.rsplit("}", 1)[0] + "}"
        
        return json.loads(content)
