"""Telegram bot workflow: /run, /investigate, /check <url>, /status, and inline buttons."""
import json, os, pathlib, re
from datetime import date

from dotenv import load_dotenv

import agent
import llm
import multi
from guard import clean_output, redact
from obs import log
from telegram import (answer_callback, edit_message, enabled, get_updates, issue_keyboard,
                      load_state, parse_ref, remember_pick, save_state, send_text)

load_dotenv()

STATE = pathlib.Path(__file__).with_name("bot_state.json")
HELP = ("Commands:\n"
        "/run - next 3 issues from today's ranked list (or a fresh search on a new day)\n"
        "/investigate [url] - investigate the last issue, or a given GitHub issue URL\n"
        "/check <url> - fetch and investigate one GitHub issue\n"
        "/skills - show skills and search settings (edit config.json to change them)\n"
        "/status - show settings, digest progress, last pick, and seen count\n"
        "/reset - start fresh: clear seen.json, digest, and old picks\n"
        "/help - show this message\n\n"
        "Buttons on issues:\n"
        "Investigate - run Investigator/Critic and show a plan\n"
        "Deeper - rerun investigation with the previous plan as feedback\n"
        "Approve - save the issue to seen.json\n"
        "Skip - save as skipped so it won't show up again\n\n"
        + agent.CONTEXT)


def _seen():
    return set(json.loads(agent.SEEN.read_text(encoding="utf-8"))) if agent.SEEN.exists() else set()


def _save_seen(seen):
    agent.SEEN.write_text(json.dumps(sorted(seen)), encoding="utf-8")


def _allowed(chat_id):
    expected = str(os.getenv("TELEGRAM_CHAT_ID", ""))
    return not expected or str(chat_id) == expected


def _store_pick(state, pick):
    key = remember_pick(state, pick)
    state["last_key"] = key
    return key


def _resolve_pick(state, key):
    pick = state.get("picks", {}).get(key)
    if pick:
        return pick
    url = parse_ref(key)
    if url:
        pick = _fetch_pick(url)
        remember_pick(state, pick)
        return pick
    raise ValueError("This button is from an older session. Send /run or /investigate <url> again.")


def _fetch_pick(url):
    match = re.search(r"github\.com/([^/]+/[^/]+)/issues/(\d+)", url)
    if not match:
        raise ValueError("Send a GitHub issue URL like /investigate https://github.com/owner/repo/issues/123")
    repo, number = match.group(1), match.group(2)
    data = multi.gh(f"/repos/{repo}/issues/{number}")
    return {
        "url": data["html_url"],
        "title": clean_output(data.get("title", ""), 200),
        "body": clean_output(redact(data.get("body") or ""), 1200),
        "score": "?",
        "why": "Manual check from Telegram.",
        "first_step": "Read the issue and the files named below.",
    }


def _format(pick, plan=None, note=""):
    parts = [multi.format_pick(pick, plan)]
    if note:
        parts.append(note)
    return "\n\n".join(parts)[:4000]


def _next_page(pool, cursor, seen):
    page, repos, last = [], set(), cursor
    for idx in range(cursor, len(pool)):
        last = idx + 1
        p = pool[idx]
        repo = p.get("repo") or "/".join(str(p.get("url", "")).split("/")[3:5])
        if p["url"] in seen or repo in repos:
            continue
        repos.add(repo)
        page.append((idx, p))
        if (len(page) >= agent.PAGE_SIZE
                or agent.MAX_REPOS and len(repos) >= agent.MAX_REPOS):
            break
    return page, last


def run_digest(chat_id, state):
    today = date.today().isoformat()
    seen = _seen()
    digest = state.get("digest") or {}
    fresh = digest.get("date") != today or not isinstance(digest.get("pool"), list)
    if fresh:
        try:
            issues = agent.filter_issues(agent.fetch_issues(), seen)
            pool = agent.rank(issues)
            raw = len(issues)
        except Exception as exc:
            send_text(f"Search failed: {clean_output(str(exc), 160)}", chat_id)
            return
        digest = {"date": today, "pool": pool, "cursor": 0, "total": len(pool)}
        state["digest"] = digest
        if not pool:
            send_text(f"Fresh search ({today}): {raw} open unclaimed issues found, "
                      "none matched your skills. Edit config.json to adjust skills.", chat_id)
            return
        header = (f"Fresh search ({today}): {raw} open unclaimed issues found, "
                  f"{len(pool)} match your skills and are ranked by ease.\n\n" + agent.CONTEXT)
    else:
        pool = digest["pool"]
        header = (f"Next batch from today's ranked list ({digest.get('cursor', 0)}/{len(pool)} shown). "
                  "A /run on a new day starts a fresh search.")
    cursor = digest.get("cursor", 0)
    page, new_cursor = _next_page(pool, cursor, seen)
    if not page:
        send_text("That's all from today's ranked list. Use /investigate on any issue, "
                  "/run tomorrow for a fresh search, or /reset to start over now.", chat_id)
        return
    send_text(header, chat_id)
    for idx, pick in page:
        key = _store_pick(state, pick)
        text = f"[{idx + 1}/{len(pool)}] " + agent.format_message([pick], total=len(pool))
        if send_text(text, chat_id, reply_markup=issue_keyboard(key)) is None:
            return
    digest["cursor"] = new_cursor


def _on_progress(chat_id, event, **data):
    if event == "start":
        send_text(f"Repo: {data['repo']} - reading the file tree...", chat_id)
    elif event == "tool_read":
        send_text(f"Reading `{clean_output(data['path'], 120)}`...", chat_id)
    elif event == "tool_search":
        send_text(f"Searching for `{clean_output(data['query'], 60)}` ({data['matches']} matches).", chat_id)
    elif event == "review":
        if data.get("approved"):
            send_text("Critic approved the plan.", chat_id)
        else:
            send_text(f"Critic rejected: {clean_output(data.get('feedback', ''), 160)}\nRevising...", chat_id)


def investigate_pick(chat_id, key, state, deeper=False):
    pick = _resolve_pick(state, key)
    note = "Ran a deeper pass." if deeper else ""
    send_text(f"Investigating: {pick['title']}\n\n"
              "Reading files, then the Critic checks the plan (~1-3 minutes).", chat_id)
    issue = {"title": pick["title"], "body": pick.get("body", pick.get("why", ""))}
    if deeper and pick.get("last_plan"):
        issue["body"] = issue["body"] + f"\n\nPrevious plan to improve on:\n{pick['last_plan']}"
    multi.progress = lambda event, **data: _on_progress(chat_id, event, **data)
    try:
        plan = multi.work_on(pick, issue, critic=True)
    finally:
        multi.progress = None
    if plan:
        pick["last_plan"] = clean_output(plan["plan"], 600)
        _store_pick(state, pick)
    send_text(_format(pick, plan, note), chat_id, reply_markup=issue_keyboard(key))


def handle_message(chat_id, text, state):
    text = (text or "").strip()
    if not text:
        return
    if text.startswith("/start") or text.startswith("/help"):
        send_text(HELP, chat_id)
        return
    if text.startswith("/run"):
        run_digest(chat_id, state)
        return
    if text.startswith("/skills"):
        skills = "\n".join(f"- {name}: {', '.join(terms)}"
                           for name, terms in agent.SKILL_TERMS.items())
        ranker = ("model" if agent.RANK_WITH_LLM and agent.ranking_model_available()
                  else "keywords (fallback)" if agent.RANK_WITH_LLM else "keywords")
        msg = (f"Skills (edit {agent.CONFIG_PATH.name}):\n{skills}\n\n"
               f"Search: {', '.join(agent.LANGUAGES)}, last {agent.DAYS} days, "
               f"max {agent.MAX_COMMENTS} comments, any label, unassigned.\n"
               f"Ease ranker: {ranker}; "
               f"{agent.PAGE_SIZE} issues per /run.")
        send_text(msg, chat_id)
        return
    if text.startswith("/reset"):
        agent.SEEN.write_text("[]", encoding="utf-8")
        state["picks"] = {}
        state["last_key"] = None
        state["approved"] = []
        state.pop("digest", None)
        send_text("Fresh start: cleared seen.json, today's ranked list, and old picks. "
                  "Send /run for a fresh search.", chat_id)
        return
    if text.startswith("/status"):
        last = state.get("picks", {}).get(state.get("last_key"), {})
        digest = state.get("digest") or {}
        ranker = ("model (ease)" if agent.RANK_WITH_LLM and agent.ranking_model_available()
                  else "keywords (ease fallback)" if agent.RANK_WITH_LLM
                  else "keywords (ease)")
        msg = (f"Seen: {len(_seen())} issues. Ranker: {ranker}. "
               f"Investigator model: {llm.PROVIDER}/{llm.MODEL}.")
        if digest.get("date") == date.today().isoformat():
            msg += (f"\nToday's ranked list: {digest.get('cursor', 0)}/{digest.get('total', 0)} shown."
                    " Another /run shows the next batch.")
        else:
            msg += "\nNo ranked list for today yet. Send /run."
        if last:
            msg += f"\nLast pick: {last['title']}\n{last['url']}\nSend /investigate to inspect it."
        send_text(msg, chat_id)
        return
    if text.startswith("/investigate") or text.startswith("/check"):
        url = text.partition(" ")[2].strip()
        if url:
            pick = _fetch_pick(url)
            key = _store_pick(state, pick)
        else:
            key = state.get("last_key")
            if not key:
                send_text("Send /run first, or /investigate <github issue url>.", chat_id)
                return
        investigate_pick(chat_id, key, state)
        return
    send_text("I only understand /run, /investigate, /check, /skills, /status, /reset, and /help.", chat_id)


def handle_callback(chat_id, message_id, callback_id, data, state):
    action, _, key = (data or "").partition("|")
    if action not in {"approve", "skip", "investigate", "deeper"} or not key:
        answer_callback(callback_id, "Unknown action")
        return
    if action == "approve" or action == "skip":
        url = _resolve_pick(state, key)["url"]
        seen = _seen()
        seen.add(url)
        _save_seen(seen)
        answer_callback(callback_id, "Saved to seen.json" if action == "approve" else "Skipped")
        label = "Approved" if action == "approve" else "Skipped"
        edit_message(chat_id, message_id, f"{label}.\n{url}", reply_markup={"inline_keyboard": []})
        return
    answer_callback(callback_id, "Working on it...")
    investigate_pick(chat_id, key, state, deeper=(action == "deeper"))


def _chat_id(update):
    msg = update.get("message") or {}
    cq = update.get("callback_query") or {}
    return (msg.get("chat") or {}).get("id") or (cq.get("message", {}).get("chat") or {}).get("id")


def process_update(update, state):
    if "callback_query" in update:
        cq = update["callback_query"]
        chat_id = _chat_id(update)
        if not _allowed(chat_id):
            answer_callback(cq.get("id"), "Not authorized")
            return
        try:
            handle_callback(chat_id, cq.get("message", {}).get("message_id"),
                            cq.get("id"), cq.get("data"), state)
        except Exception as exc:
            answer_callback(cq.get("id"), clean_output(str(exc), 150))
            send_text(f"Could not finish that: {clean_output(str(exc), 200)}", chat_id)
        return
    msg = update.get("message") or {}
    chat_id = (msg.get("chat") or {}).get("id")
    if not _allowed(chat_id):
        return
    try:
        handle_message(chat_id, msg.get("text", ""), state)
    except Exception as exc:
        send_text(f"Something went wrong: {clean_output(str(exc), 200)}", chat_id)


def main():
    if not enabled():
        print("Set TELEGRAM_TOKEN and TELEGRAM_CHAT_ID in .env first.")
        return
    state = load_state(STATE)
    send_text("Issue agent is online. Send /run to fetch issues or /help for commands.")
    while True:
        try:
            updates = get_updates(offset=state.get("offset"), timeout=25)
        except Exception as exc:
            log("error", event="telegram_poll", error=type(exc).__name__, detail=str(exc)[:200])
            continue
        for update in updates:
            state["offset"] = update["update_id"] + 1
            try:
                process_update(update, state)
            except Exception as exc:
                log("error", event="telegram_update", error=type(exc).__name__,
                    detail=clean_output(str(exc), 200))
                chat_id = _chat_id(update)
                if chat_id and _allowed(chat_id):
                    send_text(f"Could not finish that: {clean_output(str(exc), 200)}", chat_id)
            save_state(STATE, state)


if __name__ == "__main__":
    main()
