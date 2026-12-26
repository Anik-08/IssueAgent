"""Observability: one JSON line per event in traces.jsonl."""
import json, pathlib, threading, time, uuid

from guard import redact

RUN_ID = uuid.uuid4().hex[:8]
TRACE = pathlib.Path(__file__).with_name("traces.jsonl")
_lock = threading.Lock()


def log(event, **data):
    data = {k: redact(v) if isinstance(v, str) else v for k, v in data.items()}
    line = json.dumps({"run": RUN_ID, "time": time.time(), "event": event, **data}) + "\n"
    with _lock, TRACE.open("a", encoding="utf-8") as f:
        f.write(line)
