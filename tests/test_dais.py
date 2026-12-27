"""End-to-end tests against a fake Ollama and fake cloud. No real model is called."""
import json
import threading
import time

import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from agents import inter_agent, providers
from agents.privacy import filter_history, private_reason
from main import app
from training import train_router as tr

PORT = 11999
fake = FastAPI()
cloud_seen, fail, efforts = [], set(), []


@fake.get("/api/tags")
def tags():
    return {"models": [{"name": "tiny:1b"}, {"name": "embed:latest"},
                       {"name": "big:cloud"}, {"name": "hidden:1b", "remote_host": "https://x"}]}


@fake.post("/api/embed")
async def embed(r: Request):
    return {"embeddings": [[len(t) / 100, t.count(" ") / 10, 1.0] for t in (await r.json())["input"]]}


@fake.post("/cloud/models/{name}")
async def native(name: str, r: Request):
    if "search" in fail:
        return StreamingResponse(iter(["no"]), status_code=429)
    body = await r.json()
    assert body["tools"] == [{"google_search": {}}]
    cloud_seen.append([{"content": c["parts"][0]["text"]} for c in body["contents"]])
    data = {"candidates": [{"content": {"parts": [{"text": "fresh"}]},
                            "groundingMetadata": {"groundingChunks": [{"web": {"uri": "u", "title": "t"}}]}}]}
    return StreamingResponse(iter([f"data: {json.dumps(data)}\n\n"]), media_type="text/event-stream")


@fake.post("/{who}/chat/completions")
async def chat(who: str, r: Request):
    body = await r.json()
    efforts.append((who, body.get("reasoning_effort")))
    if who == "cloud":
        cloud_seen.append(body["messages"])
    checking = "privacy filter" in body["messages"][-1]["content"]
    if who in fail or (who == "v1" and "answers" in fail and not checking):
        return StreamingResponse(iter(["no"]), status_code=500)
    content = body["messages"][-1]["content"]
    if "privacy filter" in content:
        text = "PRIVATE" if "zebra" in content else "PUBLIC"
    elif "answer_A" in content:
        better = "A" if "<answer_A>cloud" in content else "B"
        text = json.dumps({"winner": better if len(content) % 3 else "tie"})
    else:
        text = f"{who} line1\nline2"
    if not body.get("stream"):
        return {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": text}}]}
    chunk = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
             "choices": [{"index": 0, "delta": {"content": text}}]}
    return StreamingResponse(iter([f"data: {json.dumps(chunk)}\n\n", "data: [DONE]\n\n"]),
                             media_type="text/event-stream")


@fake.post("/v1/chat/completions")
async def ollama_chat(r: Request):
    return await chat("v1", r)


@pytest.fixture(scope="session", autouse=True)
def servers():
    # /v1/... is Ollama, /cloud/... is the cloud
    fake.router.routes.insert(0, fake.router.routes.pop())
    server = uvicorn.Server(uvicorn.Config(fake, port=PORT, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    providers.OLLAMA_URL = f"http://127.0.0.1:{PORT}"
    providers.CLOUD["gemini"] = (f"http://127.0.0.1:{PORT}/cloud", "GEMINI_API_KEY")
    yield
    server.should_exit = True


@pytest.fixture(autouse=True)
def reset(monkeypatch, tmp_path):
    cloud_seen.clear()
    fail.clear()
    monkeypatch.setattr(inter_agent, "ROUTER_PATH", str(tmp_path / "none.joblib"))


client = TestClient(app, base_url="http://localhost")


def ask(message, **extra):
    body = {"message": message, "local_model": "tiny:1b", "cloud_model": "m", "threshold": 0, **extra}
    r = client.post("/chat", json=body, headers={"X-API-Key": "test"})
    assert r.status_code == 200, r.text
    return [json.loads(x) for x in r.text.splitlines()]


def test_public_goes_to_cloud_and_keeps_newlines():
    events = ask("Explain heaps")
    assert events[0]["route"] == "cloud"
    assert events[1]["text"] == "cloud line1\nline2"
    assert events[-1]["type"] == "done"


@pytest.mark.parametrize("extra", [{}, {"local_only": True}])
def test_private_or_local_only_never_reaches_cloud_even_on_local_failure(extra):
    fail.add("v1")
    events = ask("my password is x" if not extra else "Explain heaps", **extra)
    assert events[-1]["type"] == "error" and not cloud_seen


def test_history_is_stripped_for_cloud():
    history = [{"role": "assistant", "content": "orphan"},
               {"role": "user", "content": "Explain stacks"}, {"role": "assistant", "content": "LIFO"},
               {"role": "user", "content": "my salary is low"}, {"role": "assistant", "content": "SECRET1"},
               {"role": "user", "content": "hello"}, {"role": "assistant", "content": "SECRET2", "private": True}]
    ask("Explain queues in detail please", history=history)
    assert [m["content"] for m in cloud_seen[0]] == ["Explain stacks", "LIFO", "Explain queues in detail please"]


def test_follow_up_to_private_turn_stays_local():
    events = ask("is that serious?", history=[{"role": "user", "content": "my blood pressure is 180"}])
    assert events[0]["route"] == "local" and not cloud_seen


def test_fallbacks():
    fail.add("cloud")
    assert ask("Explain heaps")[-1]["route"] == "local"
    fail.clear()
    fail.add("answers")  # local answering fails, the privacy check still works
    assert ask("Explain heaps", threshold=1)[-1]["route"] == "cloud"
    fail.clear()
    fail.add("v1")  # local model fully down: nothing can clear the message
    cloud_seen.clear()
    assert ask("Explain heaps", threshold=1)[-1]["type"] == "error" and not cloud_seen


@pytest.mark.parametrize("threshold", [0, 1])
def test_local_model_check_blocks_cloud_including_fallback(threshold):
    if threshold:
        fail.add("v1")
    ask("Explain zebra", threshold=threshold)
    assert not [m for m in cloud_seen if "privacy filter" not in m[-1]["content"]]


def test_remote_models_hidden_and_rejected():
    assert client.get("/models/local").json()["models"] == ["tiny:1b", "embed:latest"]
    for name in ("big:cloud", "hidden:1b"):
        assert client.post("/chat", json={"message": "hi", "local_model": name}).status_code == 400


def test_foreign_host_rejected():
    assert TestClient(app, base_url="http://evil.example").get("/").status_code == 400


def test_models_and_key_endpoints_fail_cleanly():
    r = client.post("/keys/test", json={"cloud_provider": "gemini"}, headers={"X-API-Key": "SECRETKEY"})
    assert r.json()["ok"] is False and "SECRETKEY" not in r.text


def test_page_and_saved_key(monkeypatch):
    store = {}
    monkeypatch.setattr(providers.keyring, "set_password", lambda s, u, p: store.update({u: p}))
    monkeypatch.setattr(providers.keyring, "get_password", lambda s, u: store.get(u))
    assert "Save key" in client.get("/").text
    r = client.post("/settings/key", json={"cloud_provider": "gemini", "key": "SECRET"})
    assert r.json() == {"ok": True} and "SECRET" not in r.text
    assert providers.saved_key("gemini") == "SECRET"


def test_state_survives(tmp_path, monkeypatch):
    import main
    monkeypatch.setattr(main, "DATA", tmp_path)
    assert client.get("/state").json() == {}
    client.put("/state", json={"cloud": "m2"})
    assert client.get("/state").json() == {"cloud": "m2"}


@pytest.mark.parametrize("text,route", [("Summarize this paragraph", "local"),
                                        ("Debug this function", "cloud")])
def test_task_rules(text, route):
    assert ask(text, threshold=None)[0]["route"] == route


def test_thinking_is_off_for_local_calls_only():
    efforts.clear()
    ask("Explain heaps")
    assert ("v1", "none") in efforts and ("cloud", None) in efforts


STOCK = "What are your thoughts on syngene stock price falling in 2026"


def test_recent_data_uses_search():
    events = ask(STOCK, threshold=None)
    assert events[0]["route"] == "cloud" and events[1]["text"] == "fresh" and "Sources" in events[2]["text"]


def test_ask_the_cloud_sends_previous_question():
    history = [{"role": "user", "content": STOCK}, {"role": "assistant", "content": "I cannot"}]
    assert ask("then ask the cloud agent", history=history, threshold=None)[0]["route"] == "cloud"
    assert [m["content"] for m in cloud_seen[-1]] == [STOCK]


def test_ask_the_cloud_never_sends_a_private_question():
    history = [{"role": "user", "content": "my salary is low"}, {"role": "assistant", "content": "ok"}]
    assert ask("ask the cloud", history=history, threshold=None)[0]["route"] == "local" and not cloud_seen


def test_repeated_ask_the_cloud_still_sends_the_real_question():
    history = [{"role": "user", "content": STOCK}, {"role": "assistant", "content": "I cannot"},
               {"role": "user", "content": "ask the cloud"}, {"role": "assistant", "content": "try again"}]
    assert ask("ask the cloud", history=history, threshold=None)[1]["text"] == "fresh"
    assert [m["content"] for m in cloud_seen[-1]] == [STOCK]


def test_failed_search_shows_error_and_no_local_guess():
    fail.add("search")
    events = ask(STOCK, threshold=None)
    assert [e["type"] for e in events] == ["meta", "error"] and "429" in events[-1]["error"]


def test_gate_fails_closed():
    assert private_reason(None) == "privacy check failed"
    assert filter_history([]) == ([], False)


def test_metrics():
    rows = [{"q_strong": 1, "q_weak": 0, "y": 1}, {"q_strong": .5, "q_weak": .5, "y": 0}]
    assert tr.apgr(rows, [1, 0]) == pytest.approx(0.75)
    assert tr.apgr(rows, [0, 0]) == pytest.approx(0.5)
    assert tr.cpt(rows, [1, 0], 1.0) == pytest.approx(0.5)
    assert tr.tune_threshold(rows, [.9, .1], 0.8) == pytest.approx(0.9)


def test_label_resume_train_and_serve(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    prompts = tmp_path / "p.txt"
    prompts.write_text("".join(f"Explain topic number {i} {'deeply ' * (i % 5)}\n" for i in range(80))
                       + "my password is x\n")
    out, cache, model = tmp_path / "own.jsonl", tmp_path / "c.jsonl", tmp_path / "r.joblib"
    import sys

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["x", *map(str, args)])
        tr.main()

    label = ("label", "--prompts", prompts, "--local-model", "tiny:1b", "--cloud-model", "m",
             "--rpm", 100000, "--out", out, "--cache", cache)
    run(*label)
    rows = tr.read_jsonl(out)
    assert len(rows) == 80 and {r["y"] for r in rows} == {0, 1}
    calls = len(cloud_seen)
    run(*label)
    assert len(cloud_seen) == calls  # resumed from disk
    for features in ("tfidf", "embed"):
        run("train", "--data", out, "--features", features, "--embed-model", "embed:latest",
            "--cache", tmp_path / "e.jsonl", "--out", model)
        monkeypatch.setattr(inter_agent, "ROUTER_PATH", str(model))
        assert ask("Explain heaps", threshold=None)[0]["reason"].startswith("trained router")


def test_non_chat_models_are_filtered():
    hidden = ["gemini-embedding-001", "imagen-4", "gemini-3-flash-tts", "whisper-large", "gemini-3-flash-live", "veo-3"]
    shown = ["gemini-3.1-flash-lite", "gpt-4o", "llama-3.3-70b", "olive-7b"]
    assert all(providers.NOT_CHAT.search(m) for m in hidden)
    assert not any(providers.NOT_CHAT.search(m) for m in shown)
