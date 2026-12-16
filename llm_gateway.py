"""LLM gateway: the only place the app talks to a language model (any OpenAI-compatible /chat/completions endpoint).
Set LLM_API_KEY, LLM_MODEL and optionally LLM_BASE_URL as environment variables or Streamlit secrets."""
import json, logging, os, re, time, urllib.request

log = logging.getLogger("llm_gateway")
working = None  # None = not tried yet, True = last call answered, False = last call failed
MESSAGES = {400: "The AI service did not accept the request. Check the model name and API key.",
            401: "The API key was not accepted. Check the key in Secrets.",
            403: "The API key does not have permission. Check the key in Secrets.",
            404: "The AI model was not found. Check the model name and web address in Secrets.",
            429: "The free usage limit is reached. Please wait a little and try again.",
            500: "The AI service had a problem. Please try again shortly.",
            503: "The AI service is busy right now. Please try again in a minute."}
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
        last_error = "The AI is not set up. Add the API key and model name in Secrets."
        return None
    url = _cfg("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
    body = {"model": _cfg("LLM_MODEL"), "messages": [{"role": "system", "content": system},
                                                     {"role": "user", "content": redact(user)}]}
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "User-Agent": "CardioCareAI/1.0", "Authorization": "Bearer " + _cfg("LLM_API_KEY")})
    global working
    for attempt in (1, 2):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                text = (json.load(r)["choices"][0]["message"]["content"] or "").strip()
            working = bool(text)
            last_error = "" if text else "The AI sent an empty reply. Please try again."
            return text or None
        except Exception as e:  # never log the prompt: it holds patient values
            code = getattr(e, "code", None)
            log.warning("LLM call failed: %s %s", type(e).__name__, code or "")
            if code in (500, 503) and attempt == 1:  # busy service: try once more
                time.sleep(2)
                continue
            working = False
            last_error = MESSAGES.get(code, "Could not reach the AI service. Check the connection and try again.")
            return None
