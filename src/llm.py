"""Minimal client for a local Ollama server, shared by every system (B0, B1, S1).

Usage (from another script)
---------------------------
    from llm import chat
    out = chat(system_prompt, user_message)   # out["text"] is the answer

How it fits in
--------------
run_b0.py, run_b1.py and run_s1.py all build a (system prompt, user message)
pair and send it through ``chat``. The only difference between the systems is
what goes into the user message (nothing, BM25 passages, or KG facts); the
model and the decoding settings are the same for all of them, set once here.

Requirements
------------
Ollama must be running locally (``ollama serve``, or the systemd service) with
the model pulled (``ollama pull llama3.1:8b``). Only the Python standard
library is used, so there is no extra dependency.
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


def chat(system: str, user: str, model: str = DEFAULT_MODEL,
         options: dict | None = None, timeout: int = 300) -> dict:
    """Send one system + user message to Ollama and return the answer.

    Parameters
    ----------
    system : str
        System prompt: the instructions and the required answer format.
    user : str
        User message: the question, plus the retrieved context for the RAG
        systems (B1 passages or S1 facts).
    model : str, optional
        Ollama model tag. Default ``llama3.1:8b``.
    options : dict or None, optional
        Overrides ``DEFAULT_OPTIONS`` key by key, e.g. ``{"num_ctx": 4096}``.
        Keys not given keep their default.
    timeout : int, optional
        Seconds to wait for one answer. Default 300; the first call loads the
        model into GPU memory and can take about 70 s.

    Returns
    -------
    dict
        ``text`` (the model's answer, stripped), ``prompt_tokens`` and
        ``output_tokens`` (as counted by Ollama), ``seconds`` (wall-clock
        time), ``model``, and ``options`` (the options actually used, saved
        with every result so a run can be reproduced).

    Raises
    ------
    RuntimeError
        If Ollama cannot be reached (it is not running) or answers with an
        error (for example, the model is not pulled).

    Notes
    -----
    Calls Ollama's ``/api/chat`` endpoint with ``stream=False``, so the whole
    answer arrives in one JSON response instead of token by token.
    """
    # Defaults first, then the caller's overrides on top ({**a, **b} keeps b's values).
    opts = {**DEFAULT_OPTIONS, **(options or {})}
    # The request body Ollama expects: a chat with one system and one user turn.
    body = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "stream": False,
        "options": opts,
    }).encode()
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    # Send it and time the full round trip.
    start = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
    except urllib.error.URLError as e:
        # Connection refused etc.: turn it into a message that says what to do.
        raise RuntimeError(f"Ollama request failed ({e}). Is the service running? "
                           f"Try: systemctl status ollama") from e
    # Ollama reports problems (e.g. unknown model) as {"error": "..."} with a reply.
    if "error" in data:
        raise RuntimeError(f"Ollama error: {data['error']}")
    # Keep the answer and the token counts; .get() because Ollama can omit the counts.
    return {
        "text": data["message"]["content"].strip(),
        "prompt_tokens": data.get("prompt_eval_count", 0),
        "output_tokens": data.get("eval_count", 0),
        "seconds": round(time.time() - start, 3),
        "model": model,
        "options": opts,
    }
