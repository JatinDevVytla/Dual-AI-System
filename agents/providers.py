"""One OpenAI-compatible client for Ollama and every cloud provider."""
import json
import os
import re
from datetime import date
from urllib.parse import urlparse

import httpx
import keyring
from openai import AsyncOpenAI

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
if urlparse(OLLAMA_URL).hostname not in ("127.0.0.1", "localhost", "::1"):
    raise RuntimeError("OLLAMA_URL must be on this machine, or 'local' would not be local.")

CLOUD = {  # name: (base_url, env var for the key)
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}


def saved_key(provider: str) -> str | None:
    try:
        return keyring.get_password("DAIS", provider)  # Windows Credential Manager
    except keyring.errors.KeyringError:
        return None


def client(provider: str, api_key: str | None = None) -> AsyncOpenAI:
    if provider == "ollama":
        # trust_env=False: a system proxy must never see local traffic
        return AsyncOpenAI(base_url=f"{OLLAMA_URL}/v1", api_key="ollama", max_retries=0,
                           http_client=httpx.AsyncClient(trust_env=False, timeout=300))
    base_url, env = CLOUD[provider]
    key = api_key or saved_key(provider) or os.getenv(env)
    if not key:
        raise ValueError(f"No API key for {provider}")
    return AsyncOpenAI(base_url=base_url, api_key=key, timeout=60, max_retries=1)


async def local_models() -> list[str]:
    async with httpx.AsyncClient(trust_env=False, timeout=10) as http:
        response = await http.get(f"{OLLAMA_URL}/api/tags")
        response.raise_for_status()
    return [
        m["name"] for m in response.json()["models"]
        if not (m.get("remote_host") or m.get("remote_model") or m["name"].endswith(("-cloud", ":cloud")))
    ]


# model ids that list fine but cannot hold a text chat
NOT_CHAT = re.compile(r"embed|imagen|image|veo|sora|lyria|tts|audio|speech|whisper|transcri|dall-e|moderation|"
                      r"guard|realtime|robotics|computer-use|aqa|[-_]live([-_]|$)", re.I)


async def cloud_models(provider: str, api_key: str | None) -> list[str]:
    async with client(provider, api_key) as c:
        ids = [m.id.removeprefix("models/") async for m in c.models.list()]
        return sorted(i for i in ids if not NOT_CHAT.search(i))


async def gemini_search(model: str, messages: list[dict], api_key: str | None):
    """Gemini's native endpoint with Google Search, so answers can use current information."""
    base, env = CLOUD["gemini"]
    key = api_key or saved_key("gemini") or os.getenv(env)
    if not key:
        raise ValueError("No API key for gemini")
    url = f"{base.removesuffix('openai/').rstrip('/')}/models/{model}:streamGenerateContent?alt=sse"
    body = {
        "systemInstruction": {"parts": [{"text": f"Today is {date.today():%d %B %Y}. Search for current facts."}]},
        "contents": [{"role": "model" if m["role"] == "assistant" else "user",
                      "parts": [{"text": m["content"]}]} for m in messages],
        "tools": [{"google_search": {}}],
    }
    sources = {}
    async with httpx.AsyncClient(timeout=90) as http:
        async with http.stream("POST", url, json=body, headers={"x-goog-api-key": key}) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                for candidate in json.loads(line[5:]).get("candidates", [])[:1]:
                    for part in candidate.get("content", {}).get("parts", []):
                        if part.get("text") and not part.get("thought"):
                            yield part["text"]
                    for chunk in candidate.get("groundingMetadata", {}).get("groundingChunks", []):
                        if "web" in chunk:
                            sources[chunk["web"]["uri"]] = chunk["web"].get("title", "source")
    if sources:
        yield "\n\nSources:\n" + "\n".join(f"{title}: {uri}" for uri, title in list(sources.items())[:5])


async def stream(provider: str, model: str, messages: list[dict], api_key: str | None = None,
                 **options):
    async with client(provider, api_key) as c:
        # local thinking models would be very slow, so ask Ollama not to think
        extra = {"reasoning_effort": "none"} if provider == "ollama" else {}
        response = await c.chat.completions.create(model=model, messages=messages, stream=True, **extra, **options)
        async for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
