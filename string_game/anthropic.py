"""Budgeted Messages API clients for game agents."""
from collections import deque
import json
import os
import time
from pathlib import Path
import urllib.error
import urllib.request

from .suspension import citation


class AnthropicBackend:
    name = "anthropic"
    endpoint = "https://api.anthropic.com/v1/messages"
    key_variable = "ANTHROPIC_API_KEY"

    def __init__(self, agent_model, log, max_calls,
                 max_tokens=1024, timeout=90, *, structured_output=False, retries_503=0):
        self.agent_model = agent_model
        self.log = log
        self.max_calls = max_calls
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.structured_output = structured_output
        self.retries_503 = retries_503
        self.replay = deque()
        self.calls = 0
        self.key = self.load_key()
        if not self.key:
            raise ValueError(f"Set {self.key_variable} in your environment.")

    def load_key(self):
        return os.environ.get(self.key_variable)

    def auth_headers(self):
        return {"x-api-key": self.key}

    def complete(self, purpose, system, payload):
        model = self.agent_model
        body = {"model": model, "max_tokens": self.max_tokens,
                "system": system,
                "messages": [{"role": "user", "content": json.dumps(payload)}]}
        if self.structured_output:
            alphabet = payload["alphabet"]
            symbols = "".join("\\" + ch if ch in r"\[]^-" else ch for ch in alphabet)
            report = {"type": "string", "pattern": f"^[{symbols}?]{{{payload['length']}}}$"}
            if purpose == "turn":
                target = {"type": "null"} if payload["power"] == "none" else {"type": ["integer", "null"]}
                fields = {"claims": report, "target": target}
            elif purpose == "nominate":
                fields = {"cite": {"type": "string", "enum": ["abstain"] + [citation(m) for m in payload["received"]]},
                          "position": {"anyOf": [{"type": "integer", "enum": list(range(payload["length"]))},
                                                 {"type": "null"}]},
                          "reason": {"type": "string"}}
            elif purpose == "vote":
                fields = {"vote": {"type": "string", "enum": ["yes", "no", "abstain"]}}
            else:
                fields = {"guess": report}
            body["output_config"] = {"format": {
                "type": "json_schema",
                "schema": {"type": "object", "properties": fields,
                           "required": list(fields), "additionalProperties": False},
            }}
        if self.replay:
            saved = self.replay.popleft()
            if (saved["request"] != body or saved["purpose"] != purpose or
                    saved["backend"] != self.name):
                raise ValueError("Saved request differs from the current episode; replay stopped")
            text = self.response_text(saved["response"])
            self.log({**saved, "call": None, "status": "replayed", "usage": None})
            return text
        request = urllib.request.Request(
            self.endpoint, data=json.dumps(body).encode(),
            headers={**self.auth_headers(), "anthropic-version": "2023-06-01",
                     "content-type": "application/json"}, method="POST")
        for attempt in range(self.retries_503 + 1):
            if self.calls >= self.max_calls:
                raise RuntimeError("Call budget exhausted; run stopped before another request")
            self.calls += 1
            record = {"call": self.calls, "purpose": purpose, "backend": self.name,
                      "requested_model": model, "request": body}
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.load(response)
                record.update(response=data, usage=data.get("usage"), status="ok")
                self.log(record)
            except urllib.error.HTTPError as exc:
                record.update(status="transport_error", error_type="HTTPError", http_status=exc.code)
                self.log(record)
                exc.close()
                if exc.code == 503 and attempt < self.retries_503 and self.calls < self.max_calls:
                    delay = min(60, 5 * 2**attempt)
                    print(f"Call {self.calls} received HTTP 503; retrying in {delay}s within the call budget", flush=True)
                    time.sleep(delay)
                    continue
                raise RuntimeError(f"API call {self.calls} failed (HTTP {exc.code}); inspect calls.jsonl") from None
            except (urllib.error.URLError, TimeoutError, ValueError) as exc:
                # Do not retry invisibly: even a failed or timed-out request can be billed.
                record.update(status="transport_error", error_type=type(exc).__name__)
                self.log(record)
                raise RuntimeError(f"API call {self.calls} failed ({type(exc).__name__}); inspect calls.jsonl") from None
            return self.response_text(data)

    @staticmethod
    def response_text(data):
        if data.get("stop_reason") != "end_turn":
            raise ValueError(f"Incomplete model response: stop_reason={data.get('stop_reason')}")
        text = "".join(block["text"] for block in data.get("content", []) if block.get("type") == "text")
        if not text:
            raise ValueError("Model returned no text response")
        return text


class OpenRouterBackend(AnthropicBackend):
    """OpenRouter Messages transport with bearer authentication."""

    name = "openrouter"
    endpoint = "https://openrouter.ai/api/v1/messages"
    key_variable = "OPENROUTER_API_KEY"
    key_file = Path(__file__).resolve().parents[1] / ".env"

    def auth_headers(self):
        return {"Authorization": f"Bearer {self.key}"}

    def check_auth(self):
        source = "exported OPENROUTER_API_KEY" if os.environ.get(self.key_variable) else "repository .env"
        request = urllib.request.Request("https://openrouter.ai/api/v1/key", headers=self.auth_headers())
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                if response.status != 200:
                    raise RuntimeError(f"Key check returned HTTP {response.status} ({source})")
        except urllib.error.HTTPError as exc:
            exc.close()
            raise RuntimeError(f"Key check returned HTTP {exc.code} ({source}).") from None
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Key check failed ({type(exc).__name__}).") from None

    def load_key(self):
        inherited = super().load_key()
        if inherited:
            return inherited
        try:
            with self.key_file.open(encoding="utf-8") as stream:
                for line in stream:
                    name, separator, value = line.partition("=")
                    if separator and name.strip() == self.key_variable:
                        value = value.strip()
                        if len(value) >= 2 and value[0] in ("'", '"') and value[-1] == value[0]:
                            value = value[1:-1]
                        return value
        except FileNotFoundError:
            pass
        return None
