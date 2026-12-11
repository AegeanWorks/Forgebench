"""Model backends: scripted fakes for pipeline tests, HTTP for real models."""
import json
import re
import urllib.request

from .grade import safe_calc

FENCE = chr(96) * 3


class BackendError(RuntimeError):
    pass


class FakeBackend:
    """Deterministic scripted backend. Tier is always 'fake' (never a claim).

    Modes: oracle (uses item answer), calc-oracle (math via CALC round),
    code-oracle (uses item solution), wrong (always fails), empty.
    Item fields are harness-side only; HttpBackend never sees them.
    """

    tier = "fake"
    deterministic = True

    def __init__(self, mode="oracle", model="fake"):
        self.mode = mode
        self.model = model
        self.calls = 0

    def chat(self, messages, max_tokens=256, timeout_s=30, item=None, temperature=0.0):
        self.calls += 1
        item = item or {}
        user = next((m["content"] for m in reversed(messages)
                     if m.get("role") == "user"), "")
        if self.mode == "empty":
            return ""
        if self.mode == "wrong":
            return "I cannot solve this.\nFINAL: 0"
        if self.mode == "oracle":
            answer = item.get("answer", "0")
            return "Reasoning step one.\nReasoning step two.\nFINAL: " + str(answer)
        if self.mode == "calc-oracle":
            if "CALC_RESULT" not in user:
                return "Compute first.\nCALC: " + str(item.get("expr", "1+1"))
            result = user.split("CALC_RESULT:")[-1].strip().splitlines()[0]
            return "Using the tool result.\nFINAL: " + result
        if self.mode == "code-oracle":
            return FENCE + "python\n" + str(item.get("solution", "pass")) + "\n" + FENCE
        if self.mode == "mixed":
            if item.get("kind") == "code":
                return FENCE + "python\n" + str(item.get("solution", "pass")) + "\n" + FENCE
            if "CALC_RESULT" not in user and item.get("expr"):
                return "Compute first.\nCALC: " + str(item["expr"])
            if "CALC_RESULT" in user:
                result = user.split("CALC_RESULT:")[-1].strip().splitlines()[0]
                return "Using the tool result.\nFINAL: " + result
            return "Reasoning step one.\nReasoning step two.\nFINAL: " + str(item.get("answer", "0"))
        return ""

    def tool_use_mode(self):
        return self.mode


class HttpBackend:
    """OpenAI-compatible chat endpoint (e.g. a local llama.cpp server)."""

    tier = "http"
    deterministic = True

    def __init__(self, base_url, model="local-model"):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.calls = 0

    def chat(self, messages, max_tokens=256, timeout_s=30, item=None, temperature=0.0):
        self.calls += 1
        body = json.dumps({"model": self.model, "messages": messages,
                           "temperature": temperature, "max_tokens": max_tokens}).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/chat/completions", data=body,
            headers={"Content-Type": "application/json",
                     "User-Agent": "forgebench/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except (OSError, ValueError) as exc:
            raise BackendError("http backend failed: " + str(exc)) from exc
        try:
            return payload["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise BackendError("unexpected chat response shape") from exc


def calc_reply(text):
    """If text asks for CALC, return the tool reply text, else None."""
    match = re.search(r"CALC\s*:\s*([0-9+\-*/(). ]+)", text or "")
    if not match:
        return None
    try:
        value = safe_calc(match.group(1).strip())
    except (ValueError, ZeroDivisionError, SyntaxError):
        return "CALC_ERROR: could not evaluate"
    if float(value).is_integer():
        value = int(value)
    return "CALC_RESULT: " + str(value)