import json
import os
import time
from pathlib import Path
from typing import Literal

import keyring
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agents import inter_agent, providers
from agents.privacy import filter_history, private_reason

LOCAL_PROMPT = ("You are the on-device assistant in DAIS. Answer everyday questions briefly. You cannot "
                "browse or check current information. If a question needs that, say so and tell the "
                "user to type: ask the cloud. Never invent app features, accounts or results.")

app = FastAPI(title="Dual AI System API")
# blocks DNS rebinding from web pages; run uvicorn on 127.0.0.1 only
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

app.mount("/fonts", StaticFiles(directory=Path(__file__).parent / "static" / "fonts"), name="fonts")
app.mount("/vendor", StaticFiles(directory=Path(__file__).parent / "static" / "vendor"), name="vendor")


Provider = Literal["gemini", "openai", "groq", "openrouter"]


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    private: bool = False


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    history: list[Message] = []
    local_model: str
    cloud_provider: Provider = "gemini"
    cloud_model: str | None = None
    local_only: bool = False
    threshold: float | None = Field(None, ge=0, le=1)


class KeyTest(BaseModel):
    cloud_provider: Provider


def safe_error(e: Exception) -> str:
    status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)  # never echo messages: they can hold keys
    return f"{type(e).__name__}" + (f" (HTTP {status})" if status else "")


@app.get("/")
def root():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


DATA = Path(os.getenv("DAIS_DATA") or Path(os.getenv("APPDATA", Path.home())) / "DAIS")


@app.get("/logo.png")
def logo():
    return FileResponse(Path(__file__).parent / "static" / "logo.png")


# chats and choices live in a file: browser storage is tied to the port, which changes each launch
@app.get("/state")
def get_state():
    try:
        return json.loads((DATA / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


@app.put("/state")
def put_state(state: dict):
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = DATA / "state.tmp"
    tmp.write_text(json.dumps(state), encoding="utf-8")
    tmp.replace(DATA / "state.json")
    return {"ok": True}


class NewKey(BaseModel):
    cloud_provider: Provider
    key: str = Field(min_length=1, max_length=500)


@app.post("/settings/key")
def save_key(body: NewKey):
    try:
        keyring.set_password("DAIS", body.cloud_provider, body.key)
    except keyring.errors.KeyringError:
        raise HTTPException(500, "Could not save the key on this computer")
    return {"ok": True}


@app.get("/models/local")
async def get_local_models():
    try:
        return {"models": await providers.local_models()}
    except Exception as e:
        raise HTTPException(503, f"Cannot reach Ollama: {safe_error(e)}")


@app.get("/models/cloud")
async def get_cloud_models(provider: Provider, x_api_key: str | None = Header(None)):
    try:
        return {"models": await providers.cloud_models(provider, x_api_key)}
    except Exception as e:
        raise HTTPException(400, safe_error(e))


@app.post("/keys/test")
async def test_key(body: KeyTest, x_api_key: str | None = Header(None)):
    try:
        await providers.cloud_models(body.cloud_provider, x_api_key)
        return {"ok": True}
    except Exception as e:
        return {"ok": False, "error": safe_error(e)}


@app.post("/chat")
async def chat(req: ChatRequest, x_api_key: str | None = Header(None)):
    try:
        available = await providers.local_models()
    except Exception as e:
        raise HTTPException(503, f"Cannot reach Ollama: {safe_error(e)}")
    if req.local_model not in available:  # also rejects Ollama's remote models
        raise HTTPException(400, "local_model is not an installed local model")

    history = [m.model_dump() for m in req.history]
    safe_history, last_private = filter_history(history)
    # "ask the cloud" on its own means: send my previous question there
    target, cloud_history = req.message, safe_history
    force = bool(inter_agent.ASK_CLOUD.search(req.message))
    if force and len(req.message) < 60 and history:
        # skip earlier "ask the cloud" messages: the real question is before them
        asked = [i for i, m in enumerate(safe_history) if m["role"] == "user"
                 and not (len(m["content"]) < 60 and inter_agent.ASK_CLOUD.search(m["content"]))]
        if asked and not last_private and not private_reason(req.message):
            target, cloud_history = safe_history[asked[-1]]["content"], safe_history[:asked[-1]]
        else:
            force = False
    if last_private and inter_agent.ASK_CLOUD.search(req.message) and len(req.message) < 60:
        route, reason, score, private = "local", "private: the previous question stays here", None, True
    else:
        route, reason, score, private = await inter_agent.decide(
            target, req.local_only, last_private, req.threshold, req.local_model, force)
    search = req.cloud_provider == "gemini" and bool(inter_agent.RECENT.search(target))
    if route == "cloud" and not req.cloud_model:
        route, reason = "local", "no cloud model chosen"
    question = {"role": "user", "content": req.message}
    cloud_question = {"role": "user", "content": target}
    full = [{"role": m["role"], "content": m["content"]} for m in history] + [question]

    async def events():
        start = time.perf_counter()

        def line(**data):
            return json.dumps(data) + "\n"

        attempts = [(route, reason)]
        if route == "cloud":
            if not search:  # a local model would only invent current facts
                attempts.append(("local", "cloud failed"))
        elif not private and not req.local_only and req.cloud_model:
            attempts.append(("cloud", "local model failed"))

        for used, why in attempts:
            # a fallback to the cloud needs the same second check as a routed message
            if used == "cloud" and why == "local model failed" and not await inter_agent.model_says_public(
                    req.message, req.local_model):
                return
            sent = False
            yield line(type="meta", route=used, reason=why, score=score, private=private)
            try:
                if used == "local":
                    tokens = providers.stream("ollama", req.local_model,
                                              [{"role": "system", "content": LOCAL_PROMPT}] + full)
                else:
                    messages = cloud_history + [cloud_question]
                    tokens = (providers.gemini_search(req.cloud_model, messages, x_api_key) if search else
                              providers.stream(req.cloud_provider, req.cloud_model, messages, x_api_key))
                async for token in tokens:
                    sent = True
                    yield line(type="token", text=token)
                if sent:
                    yield line(type="done", route=used,
                               latency_ms=round((time.perf_counter() - start) * 1000))
                    return
                error = "empty reply"
            except Exception as e:
                error = safe_error(e)
            yield line(type="error", route=used, error=error)
            if sent:  # do not splice a second answer onto a partial one
                return

    return StreamingResponse(events(), media_type="application/x-ndjson")
