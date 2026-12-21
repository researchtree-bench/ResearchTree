"""
Multi-provider LLM client used by the paper filter and the API-based tree builder.

Supports:
- Anthropic (ANTHROPIC_API_KEY)
- OpenAI (OPENAI_API_KEY)
- Ollama (local models, no key)
"""

import asyncio
import json
import logging
import os
from dataclasses import dataclass
from typing import Literal, Optional, Tuple

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

Provider = Literal["anthropic", "openai", "ollama"]


@dataclass
class UsageStats:
    """Token and credit usage statistics from API calls."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    credits_used: float = 0.0
    credits_remaining: Optional[float] = None

    def __add__(self, other: "UsageStats") -> "UsageStats":
        """Accumulate usage stats."""
        return UsageStats(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            credits_used=self.credits_used + other.credits_used,
            credits_remaining=other.credits_remaining,  # Use latest
        )

    def to_dict(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "credits_used": self.credits_used,
            "credits_remaining": self.credits_remaining,
        }


class LLMClient:
    """Unified LLM client supporting multiple providers."""

    def __init__(
        self,
        provider: Provider = "openai",
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        """
        Initialize LLM client.

        Args:
            provider: "anthropic", "openai", or "ollama"
            model: Model name (defaults based on provider)
            api_key: API key (defaults to env var)
            base_url: Custom base URL (for ollama or proxies)
        """
        self.provider = provider
        self.base_url = base_url

        # Set default models per provider
        if model is None:
            model = {
                "anthropic": "claude-3-haiku-20240307",
                "openai": "gpt-4o-mini",
                "ollama": "llama3.2",
            }.get(provider, "gpt-4o-mini")
        self.model = model

        # Get API key
        if api_key is None:
            if provider == "anthropic":
                api_key = os.getenv("ANTHROPIC_API_KEY")
            elif provider == "openai":
                api_key = os.getenv("OPENAI_API_KEY")
            # ollama doesn't need API key
        self.api_key = api_key

        # Initialize provider-specific client
        self._client = None
        self._async_client = None

    def _get_client(self):
        """Lazily initialize sync client."""
        if self._client is not None:
            return self._client

        if self.provider == "anthropic":
            from anthropic import Anthropic

            self._client = Anthropic(api_key=self.api_key)
        elif self.provider == "openai":
            from openai import OpenAI

            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        elif self.provider == "ollama":
            from openai import OpenAI

            self._client = OpenAI(
                api_key="ollama",  # ollama doesn't check this
                base_url=self.base_url or "http://localhost:11434/v1",
            )
        return self._client

    def _get_async_client(self):
        """Lazily initialize async client."""
        if self._async_client is not None:
            return self._async_client

        if self.provider == "anthropic":
            from anthropic import AsyncAnthropic

            self._async_client = AsyncAnthropic(api_key=self.api_key)
        elif self.provider == "openai":
            from openai import AsyncOpenAI

            self._async_client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
        elif self.provider == "ollama":
            from openai import AsyncOpenAI

            self._async_client = AsyncOpenAI(
                api_key="ollama",
                base_url=self.base_url or "http://localhost:11434/v1",
            )
        return self._async_client

    def complete(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> str:
        """
        Synchronous completion.

        Args:
            prompt: User prompt
            system: System prompt (optional)
            max_tokens: Max tokens in response
            temperature: Sampling temperature

        Returns:
            Model response text
        """
        client = self._get_client()

        if self.provider == "anthropic":
            kwargs = {
                "model": self.model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
            }
            if system:
                kwargs["system"] = system
            response = client.messages.create(**kwargs)
            return response.content[0].text
        else:
            # OpenAI-compatible (openai, ollama)
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

            # Build kwargs based on model type
            kwargs = {
                "model": self.model,
                "messages": messages,
            }

            # Handle special models (o3, gpt-5) that have different parameter requirements
            if self.model and "o3" in self.model.lower():
                kwargs["max_completion_tokens"] = max_tokens
            elif self.model and "gpt-5" in self.model.lower():
                kwargs["max_completion_tokens"] = max_tokens
                kwargs["temperature"] = 1  # GPT-5 only supports temperature=1
            else:
                kwargs["max_tokens"] = max_tokens
                kwargs["temperature"] = temperature

            response = client.chat.completions.create(**kwargs)
            finish_reason = response.choices[0].finish_reason
            if finish_reason != "stop":
                logger.warning(f"LLM finish_reason: {finish_reason} (may indicate truncation)")
            return response.choices[0].message.content

    async def complete_async(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> str:
        """Async completion."""
        client = self._get_async_client()

        if self.provider == "anthropic":
            kwargs = {
                "model": self.model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
            }
            if system:
                kwargs["system"] = system
            response = await client.messages.create(**kwargs)
            return response.content[0].text
        else:
            # OpenAI-compatible (openai, ollama)
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

            # Build kwargs based on model type
            kwargs = {
                "model": self.model,
                "messages": messages,
            }

            if self.model and "o3" in self.model.lower():
                kwargs["max_completion_tokens"] = max_tokens
            elif self.model and "gpt-5" in self.model.lower():
                kwargs["max_completion_tokens"] = max_tokens
                kwargs["temperature"] = 1
            else:
                kwargs["max_tokens"] = max_tokens
                kwargs["temperature"] = temperature

            response = await client.chat.completions.create(**kwargs)
            finish_reason = response.choices[0].finish_reason
            if finish_reason != "stop":
                logger.warning(f"LLM finish_reason: {finish_reason} (may indicate truncation)")
            return response.choices[0].message.content

    async def complete_async_with_usage(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> Tuple[str, UsageStats]:
        """Async completion that returns both text and usage stats."""
        client = self._get_async_client()

        if self.provider == "anthropic":
            kwargs = {
                "model": self.model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
            }
            if system:
                kwargs["system"] = system
            response = await client.messages.create(**kwargs)
            usage = UsageStats(
                prompt_tokens=response.usage.input_tokens,
                completion_tokens=response.usage.output_tokens,
                total_tokens=response.usage.input_tokens + response.usage.output_tokens,
            )
            return response.content[0].text, usage
        else:
            # OpenAI-compatible (openai, ollama)
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

            kwargs = {
                "model": self.model,
                "messages": messages,
            }

            if self.model and "o3" in self.model.lower():
                kwargs["max_completion_tokens"] = max_tokens
            elif self.model and "gpt-5" in self.model.lower():
                kwargs["max_completion_tokens"] = max_tokens
                kwargs["temperature"] = 1
            else:
                kwargs["max_tokens"] = max_tokens
                kwargs["temperature"] = temperature

            response = await client.chat.completions.create(**kwargs)

            # Check finish_reason for truncation
            finish_reason = response.choices[0].finish_reason
            if finish_reason != "stop":
                logger.warning(f"LLM finish_reason: {finish_reason} (may indicate truncation)")

            # Extract usage stats
            usage = UsageStats(
                prompt_tokens=response.usage.prompt_tokens if response.usage else 0,
                completion_tokens=response.usage.completion_tokens if response.usage else 0,
                total_tokens=response.usage.total_tokens if response.usage else 0,
            )

            return response.choices[0].message.content, usage

    async def batch_complete(
        self,
        prompts: list[str],
        system: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
        max_concurrent: int = 10,
    ) -> list[str]:
        """
        Batch async completions with concurrency limit.

        Args:
            prompts: List of prompts
            system: Shared system prompt
            max_tokens: Max tokens per response
            temperature: Sampling temperature
            max_concurrent: Max concurrent requests

        Returns:
            List of responses (same order as prompts)
        """
        semaphore = asyncio.Semaphore(max_concurrent)

        async def limited_complete(prompt: str) -> str:
            async with semaphore:
                try:
                    return await self.complete_async(prompt, system, max_tokens, temperature)
                except Exception as e:
                    logger.error(f"Error in batch completion: {e}")
                    return f"ERROR: {e}"

        tasks = [limited_complete(p) for p in prompts]
        return await asyncio.gather(*tasks)

    def complete_json(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> dict:
        """
        Completion that parses JSON response.

        Returns parsed dict, or {"error": ...} on parse failure.
        """
        response = self.complete(prompt, system, max_tokens, temperature)
        return self._parse_json(response)

    async def complete_json_async(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> dict:
        """Async completion that parses JSON response."""
        response = await self.complete_async(prompt, system, max_tokens, temperature)
        return self._parse_json(response)

    def _parse_json(self, response: str) -> dict:
        """Parse JSON from response, handling markdown code blocks and escape issues."""
        import re
        text = response.strip()

        # Handle empty response
        if not text:
            return {"error": "Empty response"}

        # Handle markdown code blocks
        if text.startswith("```"):
            lines = text.split("\n")
            # Remove first and last lines (```json and ```)
            lines = [l for l in lines if not l.strip().startswith("```")]
            text = "\n".join(lines)

        # Try parsing as-is first
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Fix LaTeX escape issues in JSON strings
        # LLMs often write \alpha, \beta, \frac{}, etc. which are invalid JSON escapes
        # Valid JSON escapes: \" \\ \/ \b \f \n \r \t \uXXXX
        # Strategy: Replace invalid \X sequences with \\X (escaped backslash)

        def fix_escapes(match):
            # Inside a JSON string, fix invalid escapes
            s = match.group(0)
            # Replace \X with \\X where X is not a valid JSON escape char
            # Valid chars after \: " \ / b f n r t u
            fixed = re.sub(r'\\([^"\\\/bfnrtu])', r'\\\\\\1', s)
            return fixed

        # Match JSON string contents (between quotes, handling escaped quotes)
        # This regex matches: "..." where ... can contain \" but not unescaped "
        fixed_text = re.sub(r'"(?:[^"\\]|\\.)*"', fix_escapes, text)

        try:
            return json.loads(fixed_text)
        except json.JSONDecodeError:
            pass

        # More aggressive fix: escape ALL lone backslashes
        # (try this if the targeted fix didn't work)
        fixed_text2 = re.sub(r'\\([^"\\\/bfnrtu])', r'\\\\\\1', text)

        try:
            return json.loads(fixed_text2)
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse JSON: {e}\nResponse: {text[:500]}")
            return {"error": str(e), "raw_response": text}


if __name__ == "__main__":
    # Quick test
    import sys

    provider = sys.argv[1] if len(sys.argv) > 1 else "anthropic"

    client = LLMClient(provider=provider)
    response = client.complete("Say 'hello' in JSON format: {\"greeting\": \"...\"}")
    print(f"Provider: {provider}")
    print(f"Model: {client.model}")
    print(f"Response: {response}")
