# DAIS (Dual AI System)

Routes each message to a local Ollama model or a cloud model you choose. Private messages stay local.

## Run
```
pip install -r requirements.txt
ollama pull qwen2.5:1.5b      # or any small local model
ollama pull all-minilm        # embeddings for the trained router
python desktop.py
```
On Windows, double-click `build.bat` to make `dist\DAIS\DAIS.exe`. No login. Paste a cloud API key in the app; it is saved in Windows Credential Manager. A trained router goes in `%APPDATA%\DAIS\router.joblib`.

## Privacy
Rules run first, then the local model must answer PUBLIC before anything goes to the cloud.
This reduces leaks but does not catch everything. Use "Local only" for anything sensitive.
On Gemini's free tier Google may use prompts and replies to improve products, with possible human review.

## Train the router
Until `models/router.joblib` exists, an untrained keyword and length heuristic is used.
```
pip install datasets
python training/train_router.py arena
python training/train_router.py label --prompts prompts.txt --local-model qwen2.5:1.5b --cloud-model <model> --rpm 5
python training/train_router.py agreement
python training/train_router.py train --data data/arena.jsonl data/own.jsonl
python training/train_router.py privacy
```
`prompts.txt` must hold only public or made-up prompts. `--features tfidf` trains without Ollama.
DistilBERT (`training/finetune_distilbert.py`) is for a free Colab or Kaggle GPU and is not used by the backend yet.
The joblib router file can run code when loaded, so only load one you trained.

## Test
`PYTHONPATH=. pytest tests` (fake model servers, no network).
