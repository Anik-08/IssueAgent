import json

import pytest

import agent
import eval as ev
import multi
import telegram
import telegram_bot
from guard import clean_output, redact, safe_path
from llm import extract_json, reset_pacing


def test_blocks_secret_and_unknown_files():
    files = [".env", "config/secrets.yml", "app.py", "src/tokens.py"]
    assert safe_path("app.py", files)
    assert safe_path("src/tokens.py", files)
    assert not safe_path(".env", files)
    assert not safe_path("config/secrets.yml", files)
    assert not safe_path("config/id_rsa", files)
    assert not safe_path("../etc/passwd", files)


def test_redacts_and_strips_links():
    assert "ghp_" not in redact("token ghp_" + "a" * 36)
    assert "AKIA" not in redact("key AKIA1234567890ABCDEF")
    assert "evil" not in clean_output("see http://evil.example/x")
    assert "evil" not in clean_output("see [docs](https://evil.example/x)")
    assert "evil" not in clean_output("see www.evil.example")
    assert len(clean_output("x" * 5000, limit=100)) == 100


@pytest.mark.parametrize("raw,expect,result", [
    ('{"a": 1}', dict, {"a": 1}),
    ('```json\n{"a": 1}\n```', dict, {"a": 1}),
    ('Here you go: {"a": 1} thanks', dict, {"a": 1}),
    ('[{"url": "u"}]', list, [{"url": "u"}]),
    ('```json\n[{"url": "u"}]\n```', list, [{"url": "u"}]),
])
def test_extract_json(raw, expect, result):
    assert extract_json(raw, expect=expect) == result


@pytest.mark.parametrize("raw,expect", [
    ("no json here", dict),
    ('{"a": broken}', dict),
    ('{"a": 1}', list),
    ("", dict),
])
def test_extract_json_rejects_garbage(raw, expect):
    with pytest.raises(ValueError):
        extract_json(raw, expect=expect)


def test_filter_issues():
    issues = [
        {"html_url": "u1", "title": "Fix [bad](http://evil.test)", "body": "x" * 500, "comments": 2},
        {"html_url": "u2", "title": "Old", "body": None, "comments": 0},
        {"html_url": "u3", "title": "Busy", "body": "y", "comments": 8},
        {"html_url": "u4", "title": "PR", "body": "y", "comments": 0, "pull_request": {}},
        {"html_url": "u5", "title": "Assigned", "body": "z", "comments": 0,
         "assignees": [{"login": "someone"}]},
        {"html_url": "u6", "title": "Closed", "body": "z", "comments": 0, "state": "closed"},
    ]
    got = agent.filter_issues(issues, {"u2"})
    assert [i["url"] for i in got] == ["u1"]
    assert "evil" not in got[0]["title"]
    assert len(got[0]["body"]) == 400


def test_fetch_searches_recent_open_unassigned_issues_without_label_filter(monkeypatch):
    captured = {}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"items": []}

    def fake_get(url, headers, params, timeout):
        captured.update(params)
        return Response()

    monkeypatch.setattr(agent.requests, "get", fake_get)
    monkeypatch.setattr(agent, "LANGUAGES", ["python"])
    monkeypatch.setattr(agent, "DAYS", 5)
    agent.fetch_issues()
    assert "is:issue" in captured["q"]
    assert "is:open" in captured["q"]
    assert "no:assignee" in captured["q"]
    assert "language:python" in captured["q"]
    assert "created:>" in captured["q"]
    assert "good first issue" not in captured["q"]
    assert "label:" not in captured["q"]


def test_rank_sorts_dedupes_and_sanitizes(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(agent, "RANK_WITH_LLM", True)
    u1, u2 = "https://github.com/o/one/issues/1", "https://github.com/o/two/issues/2"
    issues = [
        {"url": u1, "title": "Python One", "body": "body one"},
        {"url": u2, "title": "Python Two", "body": "body two"},
    ]
    reply = json.dumps([
        {"url": u1, "score": 4, "why": "see http://evil.test", "first_step": "read app.py"},
        {"url": u2, "score": 9, "why": "good fit", "first_step": "check tests"},
        {"url": u1, "score": 10, "why": "duplicate", "first_step": "x"},
        {"url": "unknown", "score": 10, "why": "bad", "first_step": "x"},
        {"url": u2, "score": "high", "why": "bad score", "first_step": "x"},
    ])
    monkeypatch.setattr(agent, "complete", lambda prompt: reply)
    picks = agent.rank(issues)
    assert [p["url"] for p in picks] == [u2, u1]
    assert "evil" not in picks[1]["why"]
    assert picks[0]["body"] == "body two"


def test_rank_uses_configured_gemini_provider(monkeypatch):
    monkeypatch.setattr(agent, "RANK_WITH_LLM", True)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    url = "https://github.com/o/repo/issues/1"
    monkeypatch.setattr(agent, "complete", lambda prompt: json.dumps([
        {"url": url, "score": 9, "ease": "easy", "why": "clear fit", "first_step": "read tests"}
    ]))
    picks = agent.rank([{"url": url, "title": "Python fix", "body": ""}])
    assert picks[0]["ranked_by"] == "model"


def test_deterministic_rank_filters_by_skills_without_model(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(agent, "RANK_WITH_LLM", False)
    monkeypatch.setattr(agent, "complete", lambda *a, **k: pytest.fail("should not call model"))
    u1 = "https://github.com/o/one/issues/1"
    u2 = "https://github.com/o/two/issues/2"
    u3 = "https://github.com/o/three/issues/3"
    issues = [
        {"url": u1, "title": "Fix React hook", "body": "Broken state update.", "labels": ["react"], "comments": 1},
        {"url": u2, "title": "Update Rust docs", "body": "Typo in Cargo guide.", "labels": [], "comments": 0},
        {"url": u3, "title": "Python + FastAPI bug", "body": "Endpoint fails.", "labels": ["python"], "comments": 3},
    ]
    picks = agent.rank(issues)
    assert [p["url"] for p in picks] == [u1, u2, u3]
    assert "React" in picks[0]["why"]
    assert "Tests & docs" in picks[1]["why"]
    assert "Python" in picks[2]["why"]


def test_rank_keeps_pool_for_pagination_and_caps_page_repos(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(agent, "RANK_WITH_LLM", False)
    issues = [
        {"url": f"https://github.com/o/repo{i}/issues/1", "title": "Python bug",
         "body": "", "labels": [], "comments": 0}
        for i in range(8)
    ] + [{"url": "https://github.com/o/repo0/issues/2", "title": "Python duplicate repo",
          "body": "", "labels": [], "comments": 0}]
    picks = agent.rank(issues)
    assert len(picks) == 9
    page = agent._cap_distinct(picks, agent.MAX_REPOS)[:agent.PAGE_SIZE]
    assert len(page) == agent.PAGE_SIZE
    assert len({p["repo"] for p in page}) == agent.PAGE_SIZE


def test_telegram_next_page_advances_across_seen_and_duplicate_repos(monkeypatch):
    pool = [
        {"url": "https://github.com/o/a/issues/1", "repo": "o/a"},
        {"url": "https://github.com/o/a/issues/2", "repo": "o/a"},
        {"url": "https://github.com/o/b/issues/1", "repo": "o/b"},
        {"url": "https://github.com/o/c/issues/1", "repo": "o/c"},
        {"url": "https://github.com/o/d/issues/1", "repo": "o/d"},
    ]
    page, cursor = telegram_bot._next_page(pool, 0, set())
    assert [p["url"] for _, p in page] == [pool[0]["url"], pool[2]["url"], pool[3]["url"]]
    assert cursor == 4
    page, cursor = telegram_bot._next_page(pool, cursor, {pool[4]["url"]})
    assert page == []
    assert cursor == len(pool)
    monkeypatch.setattr(agent, "MAX_REPOS", 2)
    page, _ = telegram_bot._next_page(pool, 0, set())
    assert len(page) == 2


def test_telegram_run_digest_paginates_by_day_without_marking_seen(monkeypatch, tmp_path):
    dates = iter(["2026-12-26", "2026-12-26", "2026-12-27"])

    class FrozenDate:
        @classmethod
        def today(cls):
            from datetime import date
            return date.fromisoformat(next(dates))

    monkeypatch.setattr(telegram_bot, "date", FrozenDate)
    monkeypatch.setattr(agent, "SEEN", tmp_path / "seen.json")
    monkeypatch.setattr(agent, "PAGE_SIZE", 3)
    monkeypatch.setattr(telegram_bot, "_seen", lambda: set())
    pool = [
        {"url": f"https://github.com/o/r{i}/issues/1", "repo": f"o/r{i}", "title": f"Issue {i}",
         "body": "", "score": 8, "why": "easy", "first_step": "start"}
        for i in range(7)
    ]
    searches = []
    monkeypatch.setattr(agent, "fetch_issues", lambda: searches.append(1) or [])
    monkeypatch.setattr(agent, "filter_issues", lambda issues, seen: [])
    monkeypatch.setattr(agent, "rank", lambda issues: pool)
    sent = []
    monkeypatch.setattr(telegram_bot, "send_text",
                        lambda text, chat_id=None, reply_markup=None: sent.append(text) or {"ok": True})
    state = {}

    telegram_bot.run_digest(42, state)
    assert [p["url"] for p in state["picks"].values() if p["url"] in {i["url"] for i in pool}] == [
        pool[0]["url"], pool[1]["url"], pool[2]["url"]
    ]
    assert state["digest"]["cursor"] == 3
    telegram_bot.run_digest(42, state)
    assert state["digest"]["cursor"] == 6
    assert len(searches) == 1
    assert not agent.SEEN.exists()
    telegram_bot.run_digest(42, state)
    assert len(searches) == 2
    assert state["digest"]["date"] == "2026-12-27"


def test_telegram_run_digest_does_not_advance_after_delivery_failure(monkeypatch):
    pool = [
        {"url": f"https://github.com/o/r{i}/issues/1", "repo": f"o/r{i}", "title": f"Issue {i}",
         "body": "", "score": 8, "why": "easy", "first_step": "start"}
        for i in range(3)
    ]
    monkeypatch.setattr(telegram_bot, "_seen", lambda: set())
    monkeypatch.setattr(agent, "PAGE_SIZE", 3)
    calls = []
    monkeypatch.setattr(telegram_bot, "send_text",
                        lambda text, *args, **kwargs: calls.append(text) or
                        ({"ok": True} if len(calls) == 1 else None))
    today = telegram_bot.date.today().isoformat()
    state = {"digest": {"date": today, "pool": pool, "cursor": 0, "total": len(pool)}}

    telegram_bot.run_digest(42, state)

    assert state["digest"]["cursor"] == 0


def test_multi_daily_run_sends_only_the_ranked_page(monkeypatch, tmp_path):
    pool = [
        {"url": f"https://github.com/o/r{i}/issues/1", "repo": f"o/r{i}", "title": f"Issue {i}",
         "body": "", "score": 8, "why": "easy", "first_step": "start"}
        for i in range(6)
    ]
    monkeypatch.setattr(multi, "SEEN", tmp_path / "seen.json")
    monkeypatch.setattr(multi, "BOT_STATE", tmp_path / "bot_state.json")
    monkeypatch.setattr(multi, "PAGE_SIZE", 3)
    monkeypatch.setattr(multi, "MAX_REPOS", 5)
    monkeypatch.setattr(multi, "fetch_issues", lambda: [{}])
    monkeypatch.setattr(multi, "filter_issues", lambda issues, seen: [{}])
    monkeypatch.setattr(multi, "rank", lambda issues: pool)
    investigations = []
    monkeypatch.setattr(multi, "work_on",
                        lambda pick, issue, critic=True: investigations.append(pick["url"]) or
                        {"files": ["app.py"], "plan": "fix"})
    sent = []
    monkeypatch.setattr(multi, "send_text",
                        lambda text, **kwargs: sent.append(text) or {"ok": True})

    multi.main()

    assert investigations == [pool[0]["url"], pool[1]["url"]]
    issue_messages = [text for text in sent if "https://github.com/" in text]
    assert len(issue_messages) == 3
    assert [pool[i]["url"] in "\n".join(issue_messages) for i in range(3)] == [True, True, True]
    assert pool[3]["url"] not in "\n".join(issue_messages)


def test_send_delivers_sanitized_text(monkeypatch, tmp_path):
    sent = {}
    monkeypatch.setenv("TELEGRAM_TOKEN", "123:abc")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    monkeypatch.setattr(agent, "BOT_STATE", tmp_path / "state.json")
    monkeypatch.setattr(telegram, "api", lambda method, **payload: sent.update(payload) or {"message_id": 1})
    pick = {"score": 8, "title": "Fix bug", "url": "https://github.com/o/r/issues/1",
            "why": "see http://evil.test", "first_step": "read app.py"}
    assert agent.send(agent.format_message([pick]) + " ghp_" + "a" * 36, pick=pick) is True
    assert "evil" not in sent["text"]
    assert "ghp_" not in sent["text"]
    assert sent["chat_id"] == "42"
    cb = sent["reply_markup"]["inline_keyboard"][0][0]["callback_data"]
    assert cb.startswith("investigate|") and len(cb) <= 64


def test_validate_result():
    files = ["app.py", "README.md", ".env"]
    assert multi.validate_result({"files": ["app.py"], "plan": "edit it"}, files) is None
    assert multi.validate_result({"files": [".env"], "plan": "x"}, files)
    assert multi.validate_result({"files": ["ghost.py"], "plan": "x"}, files)
    assert multi.validate_result({"files": [], "plan": "x"}, files)
    assert multi.validate_result({"files": "app.py", "plan": "x"}, files)
    assert multi.validate_result({"files": ["app.py"]}, files)


def test_critic_rejects_invented_file_without_model_call(monkeypatch):
    monkeypatch.setattr(multi, "ask", lambda *a, **k: pytest.fail("should not call model"))
    ok, feedback = multi.review({}, {"files": ["nope.py"], "plan": "x"}, ["app.py"], "")
    assert not ok
    assert "nope.py" in feedback


def test_investigate_reads_then_finishes(monkeypatch):
    replies = iter([
        {"action": "read", "path": "app.py"},
        {"action": "done", "files": ["app.py"], "plan": "change main"},
    ])
    monkeypatch.setattr(multi, "ask", lambda *a, **k: next(replies))
    monkeypatch.setattr(multi, "gh", lambda path, raw=False: "def main(): pass")
    result, notes = multi.investigate({"title": "t", "body": "b"}, "o/r", ["app.py"])
    assert result["files"] == ["app.py"]
    assert "def main" in notes


def test_investigate_search_and_blocked_path(monkeypatch):
    files = [f"pkg/file{i}.py" for i in range(150)]
    replies = iter([
        {"action": "search", "query": "file149"},
        {"action": "read", "path": ".env"},
        {"action": "done", "files": ["pkg/file149.py"], "plan": "fix"},
    ])
    monkeypatch.setattr(multi, "ask", lambda *a, **k: next(replies))
    monkeypatch.setattr(multi, "gh", lambda *a, **k: pytest.fail("secret should not be read"))
    result, notes = multi.investigate({"title": "t", "body": "b"}, "o/r", files)
    assert result["files"] == ["pkg/file149.py"]
    assert "pkg/file149.py" in notes
    assert ".env is not available" in notes


def test_investigate_skips_duplicate_reads(monkeypatch):
    reads = []
    replies = iter([
        {"action": "read", "path": "app.py"},
        {"action": "read", "path": "app.py"},
        {"action": "done", "files": ["app.py"], "plan": "fix"},
    ])
    monkeypatch.setattr(multi, "ask", lambda *a, **k: next(replies))
    monkeypatch.setattr(multi, "gh", lambda path, raw=False: reads.append(1) or "code")
    result, notes = multi.investigate({"title": "t", "body": "b"}, "o/r", ["app.py"])
    assert len(reads) == 1
    assert "already read" in notes
    assert result["files"] == ["app.py"]


def test_investigate_skips_duplicate_searches(monkeypatch):
    searches = []
    replies = iter([
        {"action": "search", "query": "missing"},
        {"action": "search", "query": "missing"},
        {"action": "done", "files": ["app.py"], "plan": "fix"},
    ])
    monkeypatch.setattr(multi, "ask", lambda *a, **k: next(replies))
    monkeypatch.setattr(multi, "log", lambda *a, **k: searches.append(1))
    result, notes = multi.investigate({"title": "t", "body": "b"}, "o/r", ["app.py"])
    assert len(searches) == 1
    assert "Already searched" in notes
    assert result["files"] == ["app.py"]


def test_investigate_forces_done_after_max_steps(monkeypatch):
    seen = []
    monkeypatch.setattr(multi, "ask", lambda *a, **k: seen.append(1) or {"action": "read", "path": "app.py"})
    monkeypatch.setattr(multi, "gh", lambda *a, **k: "code")
    result, _ = multi.investigate({"title": "t", "body": "b"}, "o/r", ["app.py"])
    assert result == {"files": [], "plan": ""}
    assert len(seen) == multi.MAX_STEPS + 1


def test_work_on_resets_budgets_and_rejects_bad_critic_path(monkeypatch):
    multi.calls = multi.tokens = 999
    monkeypatch.setattr(multi, "list_files", lambda *a, **k: ["app.py"])
    monkeypatch.setattr(multi, "investigate", lambda *a, **k: ({"files": ["app.py"], "plan": "x"}, ""))
    monkeypatch.setattr(multi, "review", lambda *a, **k: (False, "try again"))
    pick = {"url": "https://github.com/o/r/issues/1"}
    assert multi.work_on(pick, {"title": "t", "body": "b"}) is None
    assert multi.calls == 0
    assert multi.tokens == 0
    with pytest.raises(ValueError):
        multi.work_on({"url": "not-a-github-url"}, {"title": "t", "body": "b"})


def test_score():
    assert ev.score(["a", "b"], ["a"]) == {"hit": 1, "precision": 0.5, "recall": 1.0}
    assert ev.score([], ["a"]) == {"hit": 0, "precision": 0, "recall": 0}
    assert ev.score(["a"], []) == {"hit": 0, "precision": 0, "recall": 0}


def test_telegram_callback_approve_updates_seen(monkeypatch, tmp_path):
    monkeypatch.setattr(telegram_bot, "STATE", tmp_path / "state.json")
    monkeypatch.setattr(agent, "SEEN", tmp_path / "seen.json")
    monkeypatch.setattr(telegram_bot, "edit_message", lambda *a, **k: None)
    monkeypatch.setattr(telegram_bot, "answer_callback", lambda *a, **k: None)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    state = {"offset": 0, "picks": {}, "approved": []}
    key = telegram_bot._store_pick(state, {"url": "https://github.com/o/r/issues/1", "title": "T"})
    update = {"update_id": 7, "callback_query": {"id": "cb1", "data": f"approve|{key}",
             "message": {"message_id": 9, "chat": {"id": 42}}}}
    telegram_bot.process_update(update, state)
    assert "https://github.com/o/r/issues/1" in json.loads(agent.SEEN.read_text())


def test_telegram_reset_clears_seen_and_picks(monkeypatch, tmp_path):
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    monkeypatch.setattr(agent, "SEEN", tmp_path / "seen.json")
    agent.SEEN.write_text('["https://github.com/o/r/issues/1"]', encoding="utf-8")
    sent = []
    monkeypatch.setattr(telegram_bot, "send_text", lambda text, chat_id=None, reply_markup=None: sent.append(text) or {"ok": True})
    state = {"offset": 99, "picks": {"abc": {"url": "https://github.com/o/r/issues/1"}},
             "last_key": "abc", "approved": []}
    telegram_bot.process_update({"update_id": 1, "message": {"chat": {"id": 42}, "text": "/reset"}}, state)
    assert json.loads(agent.SEEN.read_text()) == []
    assert state["picks"] == {} and state["last_key"] is None and state["offset"] == 99
    assert "Fresh start" in sent[0]


def test_telegram_button_key_is_portable_and_resolves(monkeypatch, tmp_path):
    url = "https://github.com/owner/repo/issues/42"
    key = telegram.short_id(url)
    assert key == "owner/repo#42"
    assert telegram.parse_ref(key) == url
    called = []
    monkeypatch.setattr(telegram_bot, "_fetch_pick", lambda u: (
        called.append(u) or {"url": u, "title": "T", "body": "B", "score": "?", "why": "m", "first_step": "s"}
    ))
    state = {"offset": 0, "picks": {}, "approved": []}
    assert telegram_bot._resolve_pick(state, key)["url"] == url
    assert called == [url]
    assert key in state["picks"]
    assert telegram_bot._resolve_pick(state, key)["url"] == url
    assert len(called) == 1


def test_telegram_check_command_investigates(monkeypatch, tmp_path):
    sent = []
    monkeypatch.setattr(telegram_bot, "STATE", tmp_path / "state.json")
    monkeypatch.setattr(agent, "SEEN", tmp_path / "seen.json")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    monkeypatch.setattr(telegram_bot, "send_text", lambda text, chat_id=None, reply_markup=None: sent.append(text) or {"ok": True})
    monkeypatch.setattr(telegram_bot, "_fetch_pick", lambda url: {"url": url, "title": "T", "body": "B", "score": "?", "why": "m", "first_step": "s"})
    monkeypatch.setattr(multi, "work_on", lambda *a, **k: {"files": ["app.py"], "plan": "fix it"})
    state = {"offset": 0, "picks": {}, "approved": []}
    update = {"update_id": 1, "message": {"chat": {"id": 42}, "text": "/check https://github.com/o/r/issues/1"}}
    telegram_bot.process_update(update, state)
    assert any("app.py" in m for m in sent)
    key = telegram.short_id("https://github.com/o/r/issues/1")
    assert state["picks"][key]["last_plan"] == "fix it"


def test_investigate_emits_progress_events(monkeypatch):
    events = []
    replies = iter([
        {"action": "read", "path": "app.py"},
        {"action": "done", "files": ["app.py"], "plan": "fix"},
    ])
    monkeypatch.setattr(multi, "ask", lambda *a, **k: next(replies))
    monkeypatch.setattr(multi, "gh", lambda *a, **k: "code")
    monkeypatch.setattr(multi, "progress", lambda event, **data: events.append(event))
    multi.investigate({"title": "t", "body": "b"}, "o/r", ["app.py"])
    assert "tool_read" in events
    monkeypatch.setattr(multi, "progress", None)


def test_telegram_investigate_command_uses_last_pick(monkeypatch, tmp_path):
    sent = []
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    monkeypatch.setattr(telegram_bot, "send_text", lambda text, chat_id=None, reply_markup=None: sent.append(text) or {"ok": True})
    monkeypatch.setattr(multi, "work_on", lambda *a, **k: {"files": ["app.py"], "plan": "fix"})
    state = {"offset": 0, "picks": {}, "last_key": "abc", "approved": []}
    state["picks"]["abc"] = {"url": "https://github.com/o/r/issues/1", "title": "T", "body": "B",
                             "score": 8, "why": "w", "first_step": "s"}
    telegram_bot.process_update({"update_id": 1, "message": {"chat": {"id": 42}, "text": "/investigate"}}, state)
    assert any("app.py" in m for m in sent)
    assert state["picks"]["abc"]["last_plan"] == "fix"


def test_reset_pacing():
    reset_pacing()
