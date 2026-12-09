"""Minimal client for a local Ollama server, shared by every system (B0, B1, S1).

Usage (from another script):
    from llm import chat
    out = chat(system_prompt, user_message)   # out["text"] is the answer

Needs Ollama running locally (ollama serve) with the model pulled
(ollama pull llama3.1:8b). Uses only the standard library.
"""
import json
import time
import urllib.error
import urllib.request

# Ollama server and default generation settings shared by every system
# (B0, B1, S1), so all systems are compared under identical decoding.
#   temperature 0 + fixed seed -> repeatable answers for the same prompt
#   num_ctx 8192               -> room for retrieved context (Ollama's default is 4096)
#   num_predict 128            -> answers are short; this stops rambling outputs
OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.1:8b"
DEFAULT_OPTIONS = {
    "temperature": 0,
    "seed": 42,
    "num_ctx": 8192,
    "num_predict": 128,
}


# chat(system, user, model, options, timeout)
# Input:  system  - system prompt (instructions and answer format);
#         user    - user message (the question, plus retrieved context for RAG systems);
#         model   - Ollama model tag (default llama3.1:8b);
#         options - dict that overrides DEFAULT_OPTIONS key by key (optional);
#         timeout - seconds to wait for one answer (default 300; the first call
#                   loads the model into GPU memory and can take ~70 s).
# Output: dict {"text": the model's answer, "prompt_tokens", "output_tokens",
#         "seconds": wall-clock time, "model", "options": the options actually used}.
# Notes:  calls Ollama's /api/chat endpoint with stream=False, using only the
#         standard library (no extra dependency). Raises RuntimeError with a
#         readable message if Ollama is not running or returns an error.
def chat(system: str, user: str, model: str = DEFAULT_MODEL,
         options: dict | None = None, timeout: int = 300) -> dict:
    opts = {**DEFAULT_OPTIONS, **(options or {})}
    body = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "stream": False,
        "options": opts,
    }).encode()
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    start = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
    except urllib.error.URLError as e:
        raise RuntimeError(f"Ollama request failed ({e}). Is the service running? "
                           f"Try: systemctl status ollama") from e
    if "error" in data:
        raise RuntimeError(f"Ollama error: {data['error']}")
    return {
        "text": data["message"]["content"].strip(),
        "prompt_tokens": data.get("prompt_eval_count", 0),
        "output_tokens": data.get("eval_count", 0),
        "seconds": round(time.time() - start, 3),
        "model": model,
        "options": opts,
    }
