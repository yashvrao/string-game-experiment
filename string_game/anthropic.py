"""Budgeted Messages API clients for game agents."""
import json
import os
from pathlib import Path
import urllib.error
import urllib.request


class AnthropicBackend:
    name = "anthropic"
    endpoint = "https://api.anthropic.com/v1/messages"
    key_variable = "ANTHROPIC_API_KEY"

    def __init__(self, agent_model, log, max_calls,
                 max_tokens=1024, timeout=90):
        self.agent_model = agent_model
        self.log = log
        self.max_calls = max_calls
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.calls = 0
        self.key = self.load_key()
        if not self.key:
            raise ValueError(f"Set {self.key_variable} in your environment.")

    def load_key(self):
        return os.environ.get(self.key_variable)

    def complete(self, purpose, system, payload):
        if self.calls >= self.max_calls:
            raise RuntimeError("Call budget exhausted; run stopped before another request")
        self.calls += 1
        model = self.agent_model
        body = {"model": model, "max_tokens": self.max_tokens,
                "system": system,
                "messages": [{"role": "user", "content": json.dumps(payload)}]}
        record = {"call": self.calls, "purpose": purpose, "backend": self.name,
                  "requested_model": model, "request": body}
        request = urllib.request.Request(
            self.endpoint, data=json.dumps(body).encode(),
            headers={"x-api-key": self.key, "anthropic-version": "2023-06-01",
                     "content-type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
            record.update(response=data, usage=data.get("usage"), status="ok")
            self.log(record)
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            # Do not retry invisibly: even a failed or timed-out request can be billed.
            record.update(status="transport_error", error_type=type(exc).__name__)
            self.log(record)
            raise RuntimeError(f"API call {self.calls} failed ({type(exc).__name__}); inspect calls.jsonl") from None
        if data.get("stop_reason") != "end_turn":
            raise ValueError(f"Incomplete model response: stop_reason={data.get('stop_reason')}")
        text = "".join(block["text"] for block in data.get("content", []) if block.get("type") == "text")
        if not text:
            raise ValueError("Model returned no text response")
        return text


class OpenRouterBackend(AnthropicBackend):
    """OpenRouter accepts the same Messages payload and x-api-key header."""

    name = "openrouter"
    endpoint = "https://openrouter.ai/api/v1/messages"
    key_variable = "OPENROUTER_API_KEY"
    key_file = Path(__file__).resolve().parents[1] / ".env"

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
