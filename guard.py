"""Security checks enforced in code, not left to the model."""
import re

BLOCKED = re.compile(
    r"(^|/)\.env([^/]*|$)"
    r"|(^|/)(id_[a-z0-9_]*|[^/]*\.(pem|key|p12|pfx))([^/]*|$)"
    r"|(^|/)(secrets?|credentials)(/|\.[^/]*|$)"
    r"|(^|/)(\.aws|\.ssh)(/|$)"
    r"|(^|/)(token\.(json|txt|ya?ml)|\.npmrc|\.netrc|\.pypirc)$",
    re.I,
)
SECRETS = re.compile(
    r"gsk_\w{30,}|AIza[\w-]{30,}|gh[pousr]_\w{30,}|github_pat_\w{30,}"
    r"|\d{8,10}:[\w-]{35}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{20,}"
    r"|sk-[A-Za-z0-9_-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)
LINKS = re.compile(r"\[[^\]]*\]\([^)]*\)|(?:https?://|www\.|ftp://)\S+", re.I)


def safe_path(path, files):
    """Only files that are in the repo listing and do not look like secrets."""
    return isinstance(path, str) and path in files and not BLOCKED.search(path)


def redact(text):
    return SECRETS.sub("[REDACTED]", str(text))


def clean_output(text, limit=1500):
    """Strip links and secrets so an injected issue cannot send you a phishing URL."""
    return redact(LINKS.sub("[link removed]", str(text)))[:limit]
