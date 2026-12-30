"""Pluggable LLM backends for open-ended `answer` operations (zero-key demo default + OpenAI-compatible + Gemini)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
import json
import os
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nano_voice_agent.config import AppConfig


@dataclass
class LLMQuery:
    """Prompt payload sent to an open-ended answering LLM."""

    system_prompt: str
    prompt: str


@dataclass
class LLMResponse:
    """Structured reply returned by an open-ended answering LLM."""

    output: str = ""
    error: str | None = None


class LLM(ABC):
    """Abstract base class for open-ended conversational & synthesis LLM backends."""

    name: str = "llm"
    key_env: str = ""

    def __init__(self, model: str) -> None:
        self.model = model

    @classmethod
    def from_config(cls, config: AppConfig) -> LLM:
        raise NotImplementedError

    @abstractmethod
    async def query(self, query: LLMQuery) -> LLMResponse:
        """Return a complete text answer for `query`."""

    async def stream_query(self, query: LLMQuery) -> AsyncIterator[str]:
        """Yield incremental text chunks (defaults to yielding the full `query()` reply)."""
        response = await self.query(query)
        if response.error:
            raise RuntimeError(response.error)
        if response.output:
            yield response.output

    stream = stream_query

    async def aclose(self) -> None:
        """Release any underlying HTTP clients."""


class DemoAnswerer(LLM):
    """Zero-API-key deterministic answerer for offline simulator and Hugging Face Space demos.

    When the local `StepPlanner` delegates an open-ended question (`op="answer"`) after
    fetching live/simulated home state, `DemoAnswerer` formats a concise natural response
    directly from the fetched context so zero external credentials are required.
    """

    name = "demo"
    key_env = ""

    def __init__(self, model: str = "deterministic-demo") -> None:
        super().__init__(model)

    @classmethod
    def from_config(cls, config: AppConfig) -> DemoAnswerer:
        del config
        return cls()

    async def query(self, query: LLMQuery) -> LLMResponse:
        prompt = (query.prompt or "").strip()
        # Extract the fetched home-data lines when present so users see exact grounded context.
        data_lines: list[str] = []
        in_data = False
        for line in prompt.splitlines():
            stripped = line.strip()
            if stripped.lower().startswith(("home data:", "current state:", "context:", "state:")):
                in_data = True
                continue
            if in_data and stripped:
                data_lines.append(stripped)

        if data_lines:
            summary = "; ".join(data_lines[:4])
            # Clean technical symbols so the answer reads naturally when spoken aloud.
            summary = re.sub(r"\s+", " ", summary).strip()
            return LLMResponse(output=f"Based on your home state: {summary}.")

        return LLMResponse(
            output=(
                "Delegated to the conversational LLM (`op=answer`). "
                "Configure OPENAI_API_KEY, a local Ollama OPENAI_BASE_URL, or GEMINI_API_KEY "
                "for open-ended general knowledge answers."
            )
        )


class OpenAICompatibleLLM(LLM):
    """Async streaming client for any OpenAI-compatible `/v1/chat/completions` endpoint (OpenAI, Ollama, vLLM)."""

    name = "openai"
    key_env = "OPENAI_API_KEY"

    def __init__(
        self,
        *,
        api_key: str = "",
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
    ) -> None:
        super().__init__(model)
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")

    @classmethod
    def from_config(cls, config: AppConfig) -> OpenAICompatibleLLM:
        api_key = config.provider_keys.get("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY", "")
        base_url = (
            config.provider_extra.get("OPENAI_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        )
        model = (
            config.provider_extra.get("OPENAI_MODEL")
            or os.getenv("OPENAI_MODEL")
            or "gpt-4o-mini"
        )
        return cls(api_key=api_key, base_url=base_url, model=model)

    async def query(self, query: LLMQuery) -> LLMResponse:
        chunks: list[str] = []
        try:
            async for chunk in self.stream_query(query):
                chunks.append(chunk)
            return LLMResponse(output="".join(chunks).strip())
        except Exception as exc:
            return LLMResponse(error=str(exc))

    async def stream_query(self, query: LLMQuery) -> AsyncIterator[str]:
        import aiohttp

        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": True,
            "messages": [
                {"role": "system", "content": query.system_prompt},
                {"role": "user", "content": query.prompt},
            ],
        }
        url = f"{self._base_url}/chat/completions"
        timeout = aiohttp.ClientTimeout(total=60)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(url, headers=headers, json=payload) as resp:
                if resp.status >= 400:
                    body = await resp.text()
                    raise RuntimeError(f"OpenAI-compatible endpoint returned HTTP {resp.status}: {body[:200]}")
                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        event = json.loads(data_str)
                        delta = event["choices"][0].get("delta", {}).get("content", "")
                    except (ValueError, KeyError, IndexError, TypeError):
                        continue
                    if delta:
                        yield delta


class GeminiLLM(LLM):
    """Streaming Google Gemini backend using `google-genai` when installed and configured."""

    name = "gemini"
    key_env = "GEMINI_API_KEY"

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash-lite") -> None:
        super().__init__(model)
        self._api_key = api_key
        self._client: Any = None

    def _ensure_client(self) -> Any:
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self._api_key)
        return self._client

    @classmethod
    def from_config(cls, config: AppConfig) -> GeminiLLM:
        api_key = config.provider_keys.get("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY", "")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini.")
        model = (
            config.provider_extra.get("GEMINI_MODEL")
            or os.getenv("GEMINI_MODEL")
            or "gemini-2.5-flash-lite"
        )
        return cls(api_key=api_key, model=model)

    async def query(self, query: LLMQuery) -> LLMResponse:
        try:
            chunks = [c async for c in self.stream_query(query)]
            return LLMResponse(output="".join(chunks).strip())
        except Exception as exc:
            return LLMResponse(error=str(exc))

    async def stream_query(self, query: LLMQuery) -> AsyncIterator[str]:
        from google.genai import types

        client = self._ensure_client()
        stream = await client.aio.models.generate_content_stream(
            model=self.model,
            contents=query.prompt,
            config=types.GenerateContentConfig(system_instruction=query.system_prompt),
        )
        async for chunk in stream:
            text = getattr(chunk, "text", None)
            if text:
                yield text


LLMS: dict[str, type[LLM]] = {
    DemoAnswerer.name: DemoAnswerer,
    OpenAICompatibleLLM.name: OpenAICompatibleLLM,
    GeminiLLM.name: GeminiLLM,
}
LLM_DEFAULT = DemoAnswerer.name


def create_llm(config: AppConfig) -> LLM:
    """Instantiate the configured LLM backend, falling back cleanly to `DemoAnswerer`."""
    provider = (config.llm_provider or LLM_DEFAULT).strip().lower()
    cls = LLMS.get(provider)
    if cls is None:
        raise ValueError(f"Unknown LLM_PROVIDER {provider!r}; expected one of {tuple(LLMS)}")
    return cls.from_config(config)
