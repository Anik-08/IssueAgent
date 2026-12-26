"""One place to switch model providers: LLM_PROVIDER = groq (default), gemini or ollama."""
import json, os, time

import requests

PROVIDER = os.getenv("LLM_PROVIDER", "groq")
MODELS = {"groq": "openai/gpt-oss-120b",
          "gemini": "gemini-3.5-flash-lite",
          "ollama": "qwen3:8b"}
if PROVIDER not in MODELS:
    raise ValueError(f"Unknown LLM_PROVIDER {PROVIDER!r}; choose from {', '.join(MODELS)}")
MODEL = os.getenv("LLM_MODEL") or MODELS[PROVIDER]
TPM = {"groq": 8000, "gemini": 250000, "ollama": 0}[PROVIDER]
MIN_GAP = {"groq": 1, "gemini": 7, "ollama": 0}[PROVIDER]
_next = 0.0
_DECODER = json.JSONDecoder()


class LLMError(RuntimeError):
    pass


class TransientLLMError(LLMError):
    pass


def reset_pacing():
    global _next
    _next = 0.0


def _pace():
    global _next
    delay = _next - time.time()
    if delay > 0:
        time.sleep(delay)


def _set_next(start, used):
    global _next
    gap = max(MIN_GAP, used / TPM * 60 if TPM else 0)
    _next = time.time() + gap if gap else start


def _check_status(r):
    if r.status_code >= 400:
        detail = f"HTTP {r.status_code}: {r.text[:200]}"
        if r.status_code in (400, 408, 429, 500, 502, 503, 504):
            raise TransientLLMError(detail)
        raise LLMError(detail)


def _groq(prompt):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise LLMError("GROQ_API_KEY is not set")
    r = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=120,
        json={"model": MODEL, "reasoning_effort": "low",
              "messages": [{"role": "user", "content": prompt}]},
    )
    _check_status(r)
    data = r.json()
    choice = data["choices"][0]
    message = choice["message"]
    out = (message.get("content") or "").strip() or (message.get("reasoning") or "").strip()
    usage = data.get("usage") or {}
    return out, usage.get("total_tokens")


def _gemini(prompt):
    from google import genai
    try:
        interaction = genai.Client().interactions.create(
            model=MODEL, input=prompt, store=False,
            generation_config={"thinking_level": "medium"}, timeout=120)
    except Exception as e:
        raise TransientLLMError(f"Gemini request failed: {e}") from e
    return (getattr(interaction, "output_text", None) or "").strip(), None


def _ollama(prompt):
    r = requests.post("http://localhost:11434/v1/chat/completions", timeout=600,
                      json={"model": MODEL, "messages": [{"role": "user", "content": prompt}]})
    _check_status(r)
    data = r.json()
    out = (data["choices"][0]["message"].get("content") or "").strip()
    return out, (data.get("usage") or {}).get("total_tokens")


def complete(prompt, retries=1):
    """Send one prompt, pacing calls by reported or estimated token use."""
    for attempt in range(retries + 1):
        _pace()
        start = time.time()
        try:
            if PROVIDER == "groq":
                out, used = _groq(prompt)
            elif PROVIDER == "gemini":
                out, used = _gemini(prompt)
            else:
                out, used = _ollama(prompt)
        except TransientLLMError:
            _set_next(start, 0)
            if attempt == retries:
                raise
            time.sleep(5 * (attempt + 1))
            continue
        if not out:
            raise LLMError("model returned an empty response")
        used = used or (len(prompt) + len(out)) // 4
        _set_next(start, used)
        return out


def extract_json(text, expect=dict):
    """Get the first valid JSON object or array out of a model reply."""
    if not isinstance(text, str):
        raise ValueError("model reply is not text")
    text = text.strip()
    opener = "{" if expect is dict else "["
    try:
        value = json.loads(text)
        if isinstance(value, expect):
            return value
    except json.JSONDecodeError:
        pass
    for i, ch in enumerate(text):
        if ch != opener:
            continue
        try:
            value, _ = _DECODER.raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        if isinstance(value, expect):
            return value
    raise ValueError(f"no valid JSON {expect.__name__} in reply: {text[:200]!r}")
