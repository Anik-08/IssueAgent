"""Telegram helpers for sending messages and polling bot updates."""
import hashlib, json, os

import requests
from dotenv import load_dotenv

from guard import redact

load_dotenv()


def _token():
    return os.getenv("TELEGRAM_TOKEN")


def enabled():
    return bool(_token() and os.getenv("TELEGRAM_CHAT_ID"))


def short_id(url):
    """Compact, reversible key (owner/repo#N) so buttons work across CI and local bot."""
    parts = str(url).rstrip("/").split("/")
    if "github.com" in parts and len(parts) >= 7 and parts[-2] == "issues" and parts[-1].isdigit():
        ref = f"{parts[-4]}/{parts[-3]}#{parts[-1]}"
        if len(ref) <= 60:
            return ref
    return hashlib.sha1(str(url).encode("utf-8")).hexdigest()[:12]


def parse_ref(key):
    ref = str(key)
    if "#" in ref and "/" in ref:
        repo, number = ref.rsplit("#", 1)
        if "/" in repo and number.isdigit():
            return f"https://github.com/{repo}/issues/{number}"
    return None


def remember_pick(state, pick):
    key = short_id(pick["url"])
    state.setdefault("picks", {})[key] = pick
    return key


def load_state(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError, OSError):
        return {"offset": 0, "picks": {}, "approved": []}


def save_state(path, state):
    path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def _clean_error(exc, token):
    return str(exc).replace(token or "", "[TOKEN REDACTED]")[:300]


def api(method, **payload):
    token = _token()
    if not token:
        raise RuntimeError("TELEGRAM_TOKEN is not set")
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/{method}", json=payload, timeout=30)
        if r.status_code >= 400:
            raise RuntimeError(f"Telegram {method} HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
    except requests.RequestException as exc:
        raise RuntimeError(_clean_error(exc, token)) from None
    if not data.get("ok"):
        raise RuntimeError(f"Telegram {method} failed: {str(data)[:300]}")
    return data["result"]


def send_text(text, chat_id=None, reply_markup=None):
    token, chat = _token(), chat_id or os.getenv("TELEGRAM_CHAT_ID")
    text = redact(text)[:4000]
    if not (token and chat):
        print(text)
        return {"ok": True, "local": True}
    payload = {"chat_id": chat, "text": text, "disable_web_page_preview": True}
    if reply_markup:
        payload["reply_markup"] = reply_markup
    try:
        return api("sendMessage", **payload)
    except RuntimeError as exc:
        print(f"Telegram delivery failed: {_clean_error(exc, token)}")
        print(text)
        return None


def answer_callback(callback_id, text=""):
    if not callback_id:
        return
    try:
        api("answerCallbackQuery", callback_query_id=callback_id, text=text[:200])
    except RuntimeError:
        return


def edit_message(chat_id, message_id, text, reply_markup=None):
    payload = {"chat_id": chat_id, "message_id": message_id, "text": redact(text)[:4000],
               "disable_web_page_preview": True}
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup
    return api("editMessageText", **payload)


def get_updates(offset=None, timeout=25):
    payload = {"timeout": timeout, "allowed_updates": ["message", "callback_query"]}
    if offset is not None:
        payload["offset"] = offset
    token = _token()
    if not token:
        raise RuntimeError("TELEGRAM_TOKEN is not set")
    try:
        r = requests.get(f"https://api.telegram.org/bot{token}/getUpdates", params=payload,
                         timeout=timeout + 10)
        if r.status_code >= 400:
            raise RuntimeError(f"Telegram getUpdates HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
    except requests.RequestException as exc:
        raise RuntimeError(_clean_error(exc, token)) from None
    if not data.get("ok"):
        raise RuntimeError(f"Telegram getUpdates failed: {str(data)[:300]}")
    return data["result"]


def issue_keyboard(key):
    if len(key) > 60:
        raise ValueError("callback key must fit Telegram's 64-byte callback_data limit")
    rows = [[{"text": "Investigate", "callback_data": f"investigate|{key}"}]]
    rows[0].append({"text": "Deeper", "callback_data": f"deeper|{key}"})
    rows.append([
        {"text": "Approve", "callback_data": f"approve|{key}"},
        {"text": "Skip", "callback_data": f"skip|{key}"},
    ])
    return {"inline_keyboard": rows}
