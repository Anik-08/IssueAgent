# issue-agent

Telegram-driven GitHub "good first issue" scout + investigator. Finds up to 5 recent issues from different repos, matches them to your skills with plain keyword scoring (no model calls), and lets you investigate any issue with an LLM that reads the repo and proposes a reviewed plan.

## How it works
1. **Scout** (`agent.py`) — GitHub Search across `python`, `javascript`, `typescript`: open, unassigned, `good first issue`, created in the last 14 days, ≤ 8 comments.
2. **Match** (`agent.py`) — keyword score against `SKILL_TERMS`; dedupes to at most 5 different repos. Set `MATCH_WITH_LLM=1` to replace with LLM ranking.
3. **You choose** — `/investigate`, `/check <url>`, or inline buttons.
4. **Investigator + Critic** (`multi.py`) — Groq reads real files via GitHub API, produces `{files, plan}`, and a second pass checks that referenced files exist and contain no secrets.
5. **Memory** — approved/skipped/delivered URLs go to `seen.json` so they never repeat.

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env
```

`.env` variables:
| Variable | Used for |
| --- | --- |
| `GROQ_API_KEY` | Investigator + Critic (default provider) |
| `GITHUB_TOKEN` | GitHub Search and file reads |
| `TELEGRAM_TOKEN` | bot token from @BotFather |
| `TELEGRAM_CHAT_ID` | your chat id — only this chat is accepted |
| `GEMINI_API_KEY` | optional, if `LLM_PROVIDER=gemini` |
| `MATCH_WITH_LLM` | `0` default (keywords), `1` for LLM ranking |

## Run locally
```powershell
.\.venv\Scripts\python.exe telegram_bot.py
```
Telegram commands: `/run`, `/investigate [url]`, `/check <url>`, `/status`, `/reset`, `/help`.

Runtime files (gitignored): `bot_state.json` (polling offset + button keys), `traces.jsonl` (event log), `seen.json` (committed).

## GitHub Actions
- **ci.yml** — on push/PR: compileall, `pytest -q`, and a guard that fails if `.env` was committed.
- **daily.yml** — cron `30 3 * * *` UTC (9:00 AM IST) + manual dispatch: runs tests, `python multi.py`, commits `seen.json`, uploads `traces.jsonl`.

Add these repo **Settings → Secrets and variables → Actions → New repository secret**: `GROQ_API_KEY`, `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID`, and optionally `GH_TOKEN` (a PAT for higher GitHub rate limits; otherwise the built-in `GITHUB_TOKEN` is used). `GEMINI_API_KEY` only if you switch provider.

Buttons are keyed as `owner/repo#N`, so a daily Actions digest can be clicked from your locally running bot even though `bot_state.json` is not shared.

## Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
The eval harness (`eval.py`, `cases.json`) scores generated plans against real `pytest-dev/pytest` issues.
