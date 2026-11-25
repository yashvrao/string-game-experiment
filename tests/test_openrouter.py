import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from string_game.run import main


class OpenRouterTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.key_file = root / "test-credentials"
        key_path = patch("string_game.anthropic.OpenRouterBackend.key_file", self.key_file)
        key_path.start()
        self.addCleanup(key_path.stop)
        plan = root / "plan.json"
        plan.write_text(json.dumps({"base": {"honest": 1, "liars": 0, "length": 1,
                                             "window": 1, "rounds": 1}, "episodes": 1}))
        self.output = root / "results"
        self.args = ["run", "--plan", str(plan), "--output", str(self.output),
                     "--agent-model", "provider/model"]

    def run_cli(self, *extra):
        with patch.object(sys, "argv", self.args + list(extra)):
            main()

    @patch("string_game.anthropic.urllib.request.urlopen")
    @patch("string_game.anthropic.os.environ", {})
    def test_episode_uses_openrouter_and_logs_usage(self, send):
        self.key_file.write_text("OPENROUTER_API_KEY=test-credential\n")
        def reply(request, timeout):
            self.assertEqual(request.full_url, "https://openrouter.ai/api/v1/messages")
            self.assertTrue(request.get_header("X-api-key") == "test-credential")
            body = json.loads(request.data)
            self.assertEqual(body["model"], "provider/model")
            self.assertEqual(body["max_tokens"], 256)
            view = json.loads(body["messages"][0]["content"])
            symbol = view["observations"]["0"]
            answer = {"claims": symbol, "target": None} if not view["sent"] else {"guess": symbol}
            return io.BytesIO(json.dumps({
                "stop_reason": "end_turn", "usage": {"output_tokens": 6},
                "content": [{"type": "text", "text": json.dumps(answer)}],
            }).encode())

        send.side_effect = reply
        self.run_cli("--allow-paid", "--max-calls", "2")
        manifest = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual((manifest["status"], manifest["backend"], manifest["calls"]),
                         ("completed", "openrouter", 2))
        raw = (self.output / "calls.jsonl").read_text()
        self.assertNotIn("test-credential", raw)
        records = [json.loads(line) for line in raw.splitlines()]
        self.assertEqual([r["purpose"] for r in records], ["turn", "final"])
        self.assertTrue(all(r["backend"] == "openrouter" and r["usage"]["output_tokens"] == 6
                            for r in records))

    @patch("string_game.anthropic.urllib.request.urlopen")
    @patch("string_game.anthropic.os.environ", {"ANTHROPIC_API_KEY": "other-provider"})
    def test_dry_run_and_live_gates(self, send):
        self.run_cli("--dry-run")
        with self.assertRaisesRegex(ValueError, "--allow-paid"):
            self.run_cli("--max-calls", "2")
        with self.assertRaisesRegex(ValueError, "--max-calls"):
            self.run_cli("--allow-paid")
        self.assertFalse(self.output.exists())
        with self.assertRaisesRegex(ValueError, "OPENROUTER_API_KEY"):
            self.run_cli("--allow-paid", "--max-calls", "2")
        send.assert_not_called()

    @patch("string_game.anthropic.urllib.request.urlopen")
    @patch("string_game.anthropic.os.environ", {"OPENROUTER_API_KEY": "test-credential"})
    def test_limit_stops_before_final_request(self, send):
        send.return_value = io.BytesIO(json.dumps({
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": '{"claims":"?","target":null}'}],
        }).encode())
        with self.assertRaisesRegex(RuntimeError, "budget exhausted"):
            self.run_cli("--allow-paid", "--max-calls", "1")
        self.assertEqual(send.call_count, 1)
        manifest = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual((manifest["status"], manifest["calls"]), ("failed", 1))
