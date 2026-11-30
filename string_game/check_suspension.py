"""Exercise one live nomination and one live ballot inside an otherwise scripted game."""
import argparse
import json
from pathlib import Path
import tempfile

from .anthropic import OpenRouterBackend
from .game import Config, episode
from .json_io import jsonl_writer
from .policies import live_policy, scripted


def check(decide):
    config = Config(honest=9, liars=3, topology="complete", power="public_suspension")
    checked = []

    def policy(phase, view):
        # Other agents on this seed submit enough nominations to hold a vote even
        # if agent 2 abstains. Agent 2 remains eligible for the ballot.
        if view["agent"] == 2 and phase in ("nominate", "vote"):
            answer = decide(phase, view)
            checked.append((phase, answer))
            return answer
        return scripted(phase, view)

    episode(config, 999, policy, lambda event: None)
    if [phase for phase, _ in checked] != ["nominate", "vote"]:
        raise RuntimeError("Smoke check did not exercise both governance phases")
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-paid", action="store_true",
                        help="Send at most two OpenRouter requests. Default is entirely offline.")
    args = parser.parse_args()
    if not args.allow_paid:
        check(scripted)
        print("Offline check passed. Zero API requests.")
        return

    root = Path("runs")
    root.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="suspension-api-check-", dir=root))
    log = out / "calls.jsonl"
    print(f"Two-call OpenRouter smoke check. Request log: {log}", flush=True)
    with log.open("x") as stream:
        backend = OpenRouterBackend("anthropic/claude-haiku-4.5", jsonl_writer(stream),
                                    max_calls=2, max_tokens=128, structured_output=True)
        try:
            backend.check_auth()
        except RuntimeError as exc:
            raise SystemExit(f"{exc} Zero model requests sent.") from None
        print("Key accepted. Starting nomination and vote.", flush=True)
        checked = check(live_policy(backend))
    for phase, answer in checked:
        print(phase, json.dumps(answer))
    print(f"Live check passed. {backend.calls} API requests.")


if __name__ == "__main__":
    main()
