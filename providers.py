"""Provider-agnostic LLM adapters using official provider REST APIs.

The project sends extracted text only; the source PDF stays local.
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from urllib.parse import quote

import requests


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Return generated text from extracted evidence."""


class _RESTProvider(LLMProvider):
    def _post_json(self, url: str, *, headers: dict, payload: dict, timeout: int = 120) -> dict:
        response = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if not response.ok:
            # Include the provider's safe error body, but never print request headers/API keys.
            try:
                detail = response.json().get("error", {}).get("message") or response.text[:1200]
            except Exception:
                detail = response.text[:1200]
            raise RuntimeError(
                f"LLM provider returned HTTP {response.status_code}: {detail}"
            )
        return response.json()


class OpenAIProvider(_RESTProvider):
    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini").strip()
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is missing from your .env file.")

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        data = self._post_json(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            payload={"model": self.model, "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}],
                "response_format": {"type": "json_object"}, "temperature": 0.1},
        )
        return data["choices"][0]["message"]["content"]


class GroqProvider(_RESTProvider):
    """Groq's OpenAI-compatible chat-completions API."""
    def __init__(self):
        self.api_key = os.getenv("GROQ_API_KEY", "").strip()
        self.model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
        if not self.api_key:
            raise ValueError("GROQ_API_KEY is missing from your .env file.")

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        data = self._post_json(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            payload={"model": self.model, "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}],
                "response_format": {"type": "json_object"}, "temperature": 0.1},
        )
        return data["choices"][0]["message"]["content"]


class GoogleGeminiProvider(_RESTProvider):
    def __init__(self):
        self.api_key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
        self.model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
        if not self.api_key:
            raise ValueError("GOOGLE_API_KEY (or GEMINI_API_KEY) is missing from your .env file.")

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        model = quote(self.model, safe="")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        data = self._post_json(
            url, headers={"x-goog-api-key": self.api_key},
            payload={"systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1}},
        )
        return "".join(part.get("text", "") for part in data["candidates"][0]["content"].get("parts", []))


class AnthropicProvider(_RESTProvider):
    def __init__(self):
        self.api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        self.model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5").strip()
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY is missing from your .env file.")

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        data = self._post_json(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
            payload={"model": self.model, "max_tokens": 2200, "temperature": 0.1,
                "system": system_prompt, "messages": [{"role": "user", "content": user_prompt}]},
        )
        return "".join(block.get("text", "") for block in data.get("content", []) if block.get("type") == "text")


def create_provider() -> LLMProvider:
    provider = os.getenv("PROVIDER", "groq").strip().lower()
    adapters = {"openai": OpenAIProvider, "groq": GroqProvider,
                "google": GoogleGeminiProvider, "gemini": GoogleGeminiProvider,
                "anthropic": AnthropicProvider, "claude": AnthropicProvider}
    if provider not in adapters:
        raise ValueError("Unsupported PROVIDER. Choose groq, openai, google, or anthropic in .env.")
    return adapters[provider]()
