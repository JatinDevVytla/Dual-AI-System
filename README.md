# DAIS: Dual AI System

**A Windows desktop chat app that decides, message by message, whether to answer with a model on your own PC or with a cloud model.**

DAIS runs a small local model through [Ollama](https://ollama.com) alongside a cloud model of your choice. Messages that look private stay on your computer. Everyday tasks are handled locally, and harder ones go to the cloud. Every reply is labelled with where it went and why.

**Repository:** [JatinDevVytla/Dual-AI-System](https://github.com/JatinDevVytla/Dual-AI-System)
**Download:** [Latest release](https://github.com/JatinDevVytla/Dual-AI-System/releases)

---

## 1. The problem

Cloud models are capable, but every message you send leaves your computer and may count against a quota. Local models keep data on your machine, but small ones struggle with harder work. DAIS uses both and makes the choice for you, with privacy checked first.

---

## 2. Features

### Routing
- Task rules send coding, proofs, design and analysis to the cloud.
- Summarising, translating, classifying, extracting and rewriting stay local. Long inputs (over 3,000 characters) for these tasks go to the cloud.
- A trained classifier scores the remaining messages.
- The cloud threshold can be adjusted in Settings. A manual threshold overrides the task rules.
- Typing "ask the cloud" sends your previous question to the cloud, unless it was private.

### Privacy
- Pattern rules check each message before anything else.
- Your local model gives a second check before a message is sent to the cloud.
- Private turns are removed from the history sent to the cloud.
- A "Local only" switch keeps everything on your PC.

### Chat
- Streaming replies with Markdown.
- Saved, searchable chat history.
- Light, dark and system themes.
- A session dashboard counting local and cloud replies.
- Animations that respect the reduced motion setting.

### Cloud providers
- Gemini, OpenAI, Groq and OpenRouter.
- API keys are stored in Windows Credential Manager.
- With Gemini, questions about recent information use Google Search.

---

## 3. How a message is routed

```mermaid
flowchart TD
    A[Your message] --> B{Privacy rules match,<br>or refers to a private turn?}
    B -- Yes --> L[Local model]
    B -- No --> C{Local only on?}
    C -- Yes --> L
    C -- No --> D{Asked for the cloud,<br>or a known task?}
    D -- Local task --> L
    D -- Cloud task or request --> F{Local model says PUBLIC?}
    D -- No --> E{Router score<br>at or above threshold?}
    E -- No --> L
    E -- Yes --> F
    F -- No --> L
    F -- Yes --> G[Cloud model]
```

If a cloud reply fails before any text arrives, DAIS tries the local model, except for questions that need current information. If a local reply fails and the message is not private, it can fall back to the cloud after the same privacy check.

---

## 4. Technologies

| Technology | Purpose |
|---|---|
| Python | Application language |
| FastAPI and Uvicorn | Local backend |
| pywebview | Desktop window |
| HTML, CSS, JavaScript | Interface |
| Ollama | Local models |
| OpenAI Python SDK | Cloud providers through compatible APIs |
| scikit-learn | TF-IDF and logistic regression router |
| keyring | API key storage |
| NSIS | Windows installer |
| pytest | Automated tests |

---

## 5. Architecture and project structure

The interface runs in a desktop window and talks to a FastAPI server on `127.0.0.1`. The server applies the routing logic, streams the reply from Ollama or the cloud provider, and saves chats to disk.

```
Dual-AI-System/
├── agents/
│   ├── inter_agent.py       routing decisions
│   ├── privacy.py           privacy rules and history filtering
│   └── providers.py         Ollama and cloud clients
├── static/                  interface, fonts and libraries
├── training/
│   ├── train_router.py      data, labelling, training, evaluation
│   └── finetune_distilbert.py
├── tests/
├── main.py                  FastAPI server
├── desktop.py               desktop window
├── launch.pyw               entry point for the installed app
├── build.bat                builds an executable
├── install_router.bat       installs a downloaded router
└── installer.nsi            installer script
```

### API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Interface |
| POST | `/chat` | Route a message and stream the reply |
| GET | `/models/local` | List installed local models |
| GET | `/models/cloud` | List a provider's chat models |
| GET, PUT | `/state` | Load and save chats and choices |
| POST | `/settings/key` | Save an API key |
| POST | `/keys/test` | Test an API key |

---

## 6. The router

The router was trained on pairs derived from the public `lmsys/lmsys-arena-human-preference-55k` dataset (10,436 rows: 7,323 train, 1,069 validation, 2,044 test).

**APGR** measures how much of the quality gap between the weaker and stronger model is recovered across all cloud usage levels. Higher is better, and random routing is about 0.5.

| Router | Test APGR |
|---|---|
| TF-IDF + logistic regression (used) | **0.554** |
| DistilBERT, 1 epoch | 0.547 |
| DistilBERT, soft labels, 3 epochs | 0.539 |
| Random | 0.485 |
| Keyword rule | 0.484 |

TF-IDF was chosen because it performed comparably to DistilBERT at far lower cost.

---

## 7. Privacy and security

- The privacy rules cover keys and passwords, contacts, ID and account numbers, health, money, confidential content and personal details.
- Very long input, random-looking strings and mostly non-Latin text are treated as unsure and kept local.
- The server accepts only `127.0.0.1` and `localhost` hosts.
- Ollama's remote (cloud hosted) models are hidden and rejected.
- Rendered replies are sanitised with DOMPurify.
- Error messages do not echo request contents or keys.

**Important limits**
- The filter can miss things. For example, a message about a relative without "my" may pass the rules. Use **Local only** for anything sensitive.
- Chats are saved as **plain text** in `%APPDATA%\DAIS`.
- On Gemini's free tier, Google may use what you send, and people may review it.
- Load router files only from sources you trust, because `.joblib` files can run code.

---

## 8. Installation

### Requirements
- Windows 10 or 11 (64-bit) with Microsoft Edge WebView2.
- [Ollama](https://ollama.com) running on your PC.
- An API key from a supported provider for cloud replies.

### Option A: installer
1. Download `DAIS-Setup.exe` from [Releases](https://github.com/JatinDevVytla/Dual-AI-System/releases) and run it. The installer is unsigned, so Windows may show a warning.
2. Pull the models:
   ```
   ollama pull <Local Model>
   ollama pull all-minilm
   ```
3. Open DAIS, go to **Settings > Cloud**, choose a provider and save your key.

### Option B: run from source
```
git clone https://github.com/JatinDevVytla/Dual-AI-System.git
cd Dual-AI-System
pip install -r requirements.txt
ollama pull <Local Model>
python desktop.py
```

The trained router is not stored in the repository. Download `router.joblib` from Releases, put it in a `models` folder and run `install_router.bat`. Without it, DAIS uses a simple keyword and length rule.

---

## 9. Train your own router

```
pip install datasets
python training/train_router.py arena
python training/train_router.py train --data data/arena.jsonl --features tfidf
```

To train on your own model pair, label public or made-up prompts first:

```
python training/train_router.py label --prompts prompts.txt --local-model <Local Model Name> --cloud-model <Cloud Model Name> --rpm 5
python training/train_router.py agreement
python training/train_router.py train --data data/arena.jsonl data/own.jsonl --features tfidf
```

Labelling sends each prompt to the cloud provider and needs `GEMINI_API_KEY`.

---

## 10. Testing

```
pip install pytest
python -m pytest tests
```

The 25 tests use fake model servers. They cover private and local-only handling, history filtering, fallbacks, the local model check, task rules, recent-data search, API keys, saved state, router metrics and training.

---

## 11. Known limitations and future work

- Some very short messages, such as "hi" and "thanks", are scored as hard and sent to the cloud.
- The router's gain is modest and was not measured on a deployed model pair.
- The local model privacy check has not been measured.
- Text only: no images, audio or video.
- Planned: label prompts from the deployed pair, handle short messages, and widen privacy testing.

---

**Developed by:** Jatin Dev Vytla
