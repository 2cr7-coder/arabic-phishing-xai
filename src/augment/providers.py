"""One interface over Gemini and Groq: JSON replies, retry with backoff, and a log of every call.

Keys are read from the `env` file one level above the project (override with ENV_FILE).
Nothing here prints or logs a key.
"""
import json
import os
import random
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
CALL_LOG = ROOT / "data/synthetic/calls.jsonl"
_LOG_LOCK = threading.Lock()

# Model names as listed by each provider's models endpoint on 2026-11-29.
MODELS = {
    "gemini": ("gemini", "gemini-3.8-flash"),
    "gptoss": ("groq", "openai/gpt-oss-120b"),
    "allam": ("groq", "allam-2-7b"),
    "qwen": ("groq", "qwen/qwen3.8-27b"),
    # judges for the full run: a third model family that generated nothing (3.8-flash stayed at 503).
    # 3.5-flash allows only 20 requests/day on the free tier, so it graded a first sample and
    # 3.5-flash-lite graded everything; the overlap measures how far the two judges agree.
    "gemini_judge": ("gemini", "gemini-3.5-flash"),
    "gemini_lite": ("gemini", "gemini-3.5-flash-lite"),
}


def load_keys() -> None:
    load_dotenv(os.environ.get("ENV_FILE", str(ROOT.parent / "env")))


@dataclass
class Reply:
    ok: bool
    text: str = ""
    finish: str = ""
    error: str = ""
    in_tokens: int = 0
    out_tokens: int = 0
    seconds: float = 0.0
    data: dict | None = field(default=None)


def _parse_json(text: str) -> dict | None:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        t = t.rsplit("```", 1)[0]
    try:
        d = json.loads(t)
    except json.JSONDecodeError:
        s, e = t.find("{"), t.rfind("}")
        if s == -1 or e <= s:
            return None
        try:
            d = json.loads(t[s : e + 1])
        except json.JSONDecodeError:
            return None
    return d if isinstance(d, dict) else None


class Client:
    def __init__(self, key: str, max_retries: int = 8):
        load_keys()
        self.key = key
        self.provider, self.model = MODELS[key]
        self.max_retries = max_retries
        if self.provider == "gemini":
            from google import genai

            self._c = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        else:
            from groq import Groq

            self._c = Groq(api_key=os.environ["GROQ_API_KEY"], max_retries=0)

    # ---- one raw call -------------------------------------------------------------------
    def _call(self, system: str, user: str, temperature: float, max_tokens: int) -> Reply:
        if self.provider == "gemini":
            from google.genai import types

            r = self._c.models.generate_content(
                model=self.model,
                contents=user,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                    response_mime_type="application/json",
                    # judging needs little reasoning; "low" keeps latency and the daily quota down
                    thinking_config=types.ThinkingConfig(thinking_level="low"),
                ),
            )
            cand = (r.candidates or [None])[0]
            finish = str(getattr(cand, "finish_reason", "") or "")
            blocked = getattr(getattr(r, "prompt_feedback", None), "block_reason", None)
            text = r.text or ""
            um = r.usage_metadata
            return Reply(
                ok=bool(text) and not blocked,
                text=text,
                finish=f"blocked:{blocked}" if blocked else finish,
                in_tokens=getattr(um, "prompt_token_count", 0) or 0,
                out_tokens=getattr(um, "candidates_token_count", 0) or 0,
            )
        kwargs = {}
        if "gpt-oss" in self.model:
            # "low" often returned 1 message instead of N in the pilot
            kwargs["reasoning_effort"] = "medium"
        if "qwen" in self.model:
            kwargs["reasoning_format"] = "hidden"  # keep <think> text out of the JSON reply
        # No response_format: Groq's JSON validator rejected well-formed Arabic replies
        # ("json_validate_failed") in the pilot; _parse_json() handles fences and stray text instead.
        r = self._c.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=temperature,
            max_completion_tokens=max_tokens,
            **kwargs,
        )
        ch = r.choices[0]
        return Reply(
            ok=bool(ch.message.content),
            text=ch.message.content or "",
            finish=str(ch.finish_reason),
            in_tokens=r.usage.prompt_tokens,
            out_tokens=r.usage.completion_tokens,
        )

    @staticmethod
    def _retry_after(err: Exception) -> float | None:
        resp = getattr(err, "response", None)
        h = getattr(resp, "headers", None)
        if h is not None:
            v = h.get("retry-after")
            if v:
                try:
                    return float(v)
                except ValueError:
                    pass
        return None

    @staticmethod
    def _status(err: Exception) -> int | None:
        for a in ("status_code", "code"):
            v = getattr(err, a, None)
            if isinstance(v, int):
                return v
        return None

    # ---- public: JSON call with retry + logging -----------------------------------------
    def json_call(self, system: str, user: str, *, temperature: float, max_tokens: int, task: str, request_id: str) -> Reply:
        t0 = time.time()
        reply = Reply(ok=False, error="not attempted")
        for attempt in range(self.max_retries):
            try:
                reply = self._call(system, user, temperature, max_tokens)
                if reply.ok:
                    reply.data = _parse_json(reply.text)
                    if reply.data is None:
                        reply.ok, reply.error = False, "invalid JSON"
                break  # a content-level failure (blocked, empty, bad JSON) is not retried here
            except Exception as e:  # noqa: BLE001 - provider SDKs raise different classes
                status = self._status(e)
                msg = f"{type(e).__name__}({status}): {str(e)[:300]}"
                reply = Reply(ok=False, error=msg)
                # a daily quota will not recover within the backoff window, so don't wait for it
                per_day = "PerDay" in str(e)
                retryable = (status in (408, 429, 500, 502, 503, 504) or status is None) and not per_day
                if not retryable or attempt == self.max_retries - 1:
                    break
                wait = self._retry_after(e) or min(90.0, 5 * 2**attempt) + random.uniform(0, 2)
                print(f"    [{self.key}] {msg[:120]} -> retry in {wait:.0f}s", flush=True)
                time.sleep(wait)
        reply.seconds = round(time.time() - t0, 1)
        self._log(task, request_id, system, user, temperature, reply)
        return reply

    def _log(self, task, request_id, system, user, temperature, reply: Reply) -> None:
        CALL_LOG.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "task": task,
            "request_id": request_id,
            "generator": self.key,
            "provider": self.provider,
            "model": self.model,
            "temperature": temperature,
            "system": system,
            "user": user,
            "ok": reply.ok,
            "finish": reply.finish,
            "error": reply.error,
            "in_tokens": reply.in_tokens,
            "out_tokens": reply.out_tokens,
            "seconds": reply.seconds,
            "response": reply.text,
        }
        # one unbuffered write per record, so lines from several threads/processes never interleave
        data = (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
        with _LOG_LOCK, CALL_LOG.open("ab", buffering=0) as f:
            f.write(data)
