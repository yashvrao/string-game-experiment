"""Run provenance, call budgets, and durable progress for string-game experiments."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from pathlib import Path

from .anthropic import AnthropicBackend, OpenRouterBackend
from .json_io import jsonl_writer, write_json


LIVE_BACKENDS = {backend.name: backend for backend in (AnthropicBackend, OpenRouterBackend)}


@contextmanager
def experiment_run(args, metadata, planned_calls):
    live = args.backend in LIVE_BACKENDS
    limit = args.max_calls if args.max_calls is not None else planned_calls
    if limit < 1 or args.max_output_tokens < 1:
        raise ValueError("Request and output token limits must be positive")
    if live and not (args.allow_paid and args.agent_model and args.max_calls):
        raise ValueError("Live calls require --allow-paid, --agent-model, and --max-calls")

    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    package = Path(__file__).resolve().parent
    manifest = {
        **metadata,
        "schema": "string-game-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "backend": args.backend,
        "agent_model": args.agent_model if live else None,
        "evidence_label": "LIVE_MODEL_DATA" if live else "MOCK_ONLY_NOT_MODEL_EVIDENCE",
        "sampling": "Provider defaults, no API sampling seed" if live else "Deterministic scripted agents",
        "structured_output": live and args.structured_output,
        "max_output_tokens": args.max_output_tokens,
        "max_calls": limit,
        "retries_503": args.retries_503,
        "planned_calls": planned_calls,
        "source_sha256": {
            str(path.relative_to(package.parent)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(package.glob("*.py"))
            if not path.name.startswith(".") and not path.is_symlink()
        },
        "status": "running",
        "completed_episodes": [],
    }
    manifest_path = output / "manifest.json"
    write_json(manifest_path, manifest)
    context = {}
    backend = None
    try:
        with (output / "calls.jsonl").open("x") as stream:
            if live:
                backend = LIVE_BACKENDS[args.backend](
                    args.agent_model, jsonl_writer(stream, context), limit, args.max_output_tokens,
                    structured_output=args.structured_output, retries_503=args.retries_503
                )
            yield backend, manifest, context
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        manifest["calls"] = backend.calls if backend else 0
        write_json(manifest_path, manifest)
