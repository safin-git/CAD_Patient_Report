"""LLM gateway: the only place the app talks to a language model (any OpenAI-compatible /chat/completions endpoint).
Set LLM_API_KEY, LLM_MODEL and optionally LLM_BASE_URL as environment variables or Streamlit secrets."""
import json, logging, os, re, urllib.request

log = logging.getLogger("llm_gateway")
last_error = ""  # short reason for the latest failure, shown in the chat


def _cfg(name, default=""):
    if os.getenv(name):
        return os.getenv(name)
    try:
        import streamlit as st
        return st.secrets.get(name, default)
    except Exception:
        return default


def enabled():
    return bool(_cfg("LLM_API_KEY") and _cfg("LLM_MODEL"))


def redact(text):
    """Best-effort removal of emails and long ID / phone numbers. It does NOT catch names typed in a question."""
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[email]", text)
    return re.sub(r"\+?\d(?:[ -]?\d){7,}", "[number]", text)


def chat(system, user, timeout=30):
    """Reply text, or None if not configured or the call fails, so the caller can fall back to the local answer."""
    global last_error
    last_error = ""
    if not enabled():
        last_error = "LLM_API_KEY or LLM_MODEL not found in secrets"
        return None
    url = _cfg("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
    body = {"model": _cfg("LLM_MODEL"), "messages": [{"role": "system", "content": system},
                                                     {"role": "user", "content": redact(user)}]}
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "User-Agent": "CardioCareAI/1.0", "Authorization": "Bearer " + _cfg("LLM_API_KEY")})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return (json.load(r)["choices"][0]["message"]["content"] or "").strip() or None
    except Exception as e:  # never log the prompt: it holds patient values
        last_error = f"HTTP {e.code}" if hasattr(e, "code") else type(e).__name__
        log.warning("LLM call failed: %s", last_error)
        return None
