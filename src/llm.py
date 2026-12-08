import fcntl
import json
import os
import threading
from datetime import datetime, timezone

from .config import ROOT

MODEL = "gpt-4o-mini"
MAX_CALLS = 1000
LLM_DIR = ROOT / "llm"
LEDGER = LLM_DIR / "calls.jsonl"
CALL_DIR = LLM_DIR / "calls"
_lock = threading.Lock()


def _api_key():
    key = os.environ.get("OPENAI_API_KEY", "")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.strip().startswith("OPENAI_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("'\"")
    if not key:
        raise SystemExit("OPENAI_API_KEY is not set (environment or .env)")
    return key


def calls_used():
    if not LEDGER.exists():
        return 0
    with open(LEDGER, encoding="utf-8") as f:
        return sum(line.startswith('{"event": "request"') for line in f)


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _append(entry):
    LLM_DIR.mkdir(exist_ok=True)
    with open(LEDGER, "a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        fcntl.flock(f, fcntl.LOCK_UN)


def _write_call(record):
    CALL_DIR.mkdir(parents=True, exist_ok=True)
    with open(CALL_DIR / f"{record['call']:04d}.json", "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1)


class GPT:
    def __init__(self, max_calls):
        from openai import OpenAI

        self.client = OpenAI(api_key=_api_key(), max_retries=0, timeout=600)
        self.max_calls = max_calls
        self.made = 0

    def chat(self, system, user, tag, **params):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        with _lock:
            used = calls_used()
            if used >= MAX_CALLS:
                raise RuntimeError(f"GPT call limit reached ({used}/{MAX_CALLS})")
            if self.made >= self.max_calls:
                raise RuntimeError(f"per-run cap reached ({self.max_calls})")
            self.made += 1
            call = used + 1
            record = {"call": call, "tag": tag, "model": MODEL, "params": params, "request_time": _now(),
                      "input": {"messages": messages}, "output": None, "error": None}
            _append({"event": "request", "call": call, "tag": tag, "time": record["request_time"]})
            _write_call(record)
        try:
            resp = self.client.chat.completions.create(model=MODEL, messages=messages, **params)
        except Exception as e:
            record.update(response_time=_now(), error=repr(e))
            _write_call(record)
            _append({"event": "error", "call": call, "time": record["response_time"]})
            raise
        choice = resp.choices[0]
        record.update(response_time=_now(), output={
            "model": resp.model, "finish_reason": choice.finish_reason, "content": choice.message.content,
            "usage": resp.usage.model_dump() if resp.usage else None})
        _write_call(record)
        _append({"event": "response", "call": call, "time": record["response_time"]})
        return call, choice.message.content, choice.finish_reason
