# issue-agent

Telegram-driven GitHub issue scout + investigator. Finds recent open, unassigned issues across configured languages, matches them to your skills, ranks likely ease of solving, and lets you investigate any issue with an LLM that reads the repo and proposes a reviewed plan.

## How it works
1. **Scout** (`agent.py`) — GitHub Search across the languages in `config.json` for open, unassigned issues created within the configured number of days, regardless of labels, and below the comment limit.
2. **Match and rank** (`agent.py`) — keep issues mentioning configured skills, then rank by ease of solving with the model when enabled and available; otherwise use deterministic keyword scoring.
3. **Daily picks** — `/run` shows the next page from today's ranked pool. Further `/run`s continue through that same pool; the next calendar day starts a fresh search and ranking. `multi.py` also sends only the configured top page.
4. **Investigate** (`multi.py`) — Groq reads real files via GitHub API, proposes `{files, plan}`, and a second pass checks that referenced files exist and contain no secrets.
5. **Memory** — approved/skipped issues and daily-run issues with a generated plan are saved to `seen.json` and excluded from future searches.

Edit `config.json` to set `skills`, `languages`, `days`, `max_comments`, `per_language`, `page_size`, `max_repos_per_page`, and `rank_with_llm`.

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

## Run locally
```powershell
.\.venv\Scripts\python.exe telegram_bot.py
```
Telegram commands: `/run`, `/investigate [url]`, `/check <url>`, `/skills`, `/status`, `/reset`, `/help`.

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
