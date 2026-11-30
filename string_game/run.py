"""Run paired hidden-string experiments from a JSON plan."""
import argparse
from collections import defaultdict, deque
from dataclasses import asdict
from itertools import product
from pathlib import Path
import random
from statistics import mean

from .runtime import LIVE_BACKENDS, experiment_run
from .json_io import write_json, jsonl_writer, strict_json
from .game import Config, episode
from .policies import live_policy, scripted


def expand(plan):
    grid = plan.get("grid", {})
    base = plan.get("base", {})
    episodes = plan["episodes"]
    seed = plan.get("seed", 0)
    if type(episodes) is not int or episodes < 1 or type(seed) is not int:
        raise ValueError("Expected positive episodes and integer seed")
    if set(plan) - {"base", "grid", "episodes", "seed"}:
        raise ValueError("Unknown plan key")
    if not isinstance(grid, dict) or not isinstance(base, dict) or set(grid) & set(base):
        raise ValueError("Use distinct base and grid fields")
    if any(not isinstance(v, list) or not v for v in grid.values()):
        raise ValueError("Each grid dimension needs a nonempty list")
    configs = []
    for values in product(*grid.values()):
        fields = {**base, **dict(zip(grid, values))}
        if "total" in fields:
            if "honest" in fields or "liars" not in fields or type(fields["total"]) is not int or type(fields["liars"]) is not int:
                raise ValueError("Use total with an integer liar count and omit honest")
            fields["honest"] = fields.pop("total") - fields["liars"]
        configs.append(Config(**fields))
    if len(configs) != len(set(configs)):
        raise ValueError("Duplicate cells")
    runs = [(i, seed+j) for i in range(len(configs)) for j in range(episodes)]
    random.Random(seed).shuffle(runs)
    return configs, runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--plan", type=Path)
    source.add_argument("--resume-from", type=Path, metavar="RUN",
                        help="Continue the unfinished episodes of a failed live run in a new directory")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cells", type=int, nargs="+", metavar="ID",
                        help="Run only these zero-based plan cell IDs, preserving their original IDs")
    parser.add_argument("--backend", choices=(*LIVE_BACKENDS, "mock"), default=None,
                        help="Agent backend (default: openrouter)")
    parser.add_argument("--agent-model")
    parser.add_argument("--allow-paid", action="store_true")
    parser.add_argument("--max-calls", type=int)
    parser.add_argument("--retries-503", type=int, choices=range(4), default=0,
                        help="Retries per HTTP 503, each counted against --max-calls")
    parser.add_argument("--max-output-tokens", type=int)
    parser.add_argument("--structured-output", action="store_true",
                        help="Request schema-constrained JSON from a compatible live model")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    replay = defaultdict(deque)
    if args.resume_from:
        parent = strict_json((args.resume_from / "manifest.json").read_text())
        if parent["status"] != "failed" or parent["backend"] not in LIVE_BACKENDS:
            parser.error("--resume-from requires a failed live run")
        if (args.backend or args.agent_model or args.max_output_tokens is not None or args.structured_output):
            parser.error("--resume-from inherits model, backend, token limit and output format")
        args.backend = parent["backend"]
        args.agent_model = parent["agent_model"]
        args.max_output_tokens = parent["max_output_tokens"]
        args.structured_output = parent.get("structured_output", False)
        plan = parent["plan"]
    else:
        path = args.plan or Path(__file__).resolve().parents[1] / "configs" / "baseline.json"
        plan = strict_json(path.read_text())
        args.backend = args.backend or "openrouter"
        if args.max_output_tokens is None:
            args.max_output_tokens = 256
    configs, runs = expand(plan)
    if args.cells is not None:
        selected = set(args.cells)
        if not selected <= set(range(len(configs))):
            parser.error(f"--cells must be between 0 and {len(configs) - 1}")
        runs = [(cell, seed) for cell, seed in runs if cell in selected]
    if args.resume_from:
        completed = set(parent["completed_episodes"])
        allowed = {tuple(run) for run in parent["run_order"]}
        runs = [(i, seed) for i, seed in runs
                if (i, seed) in allowed and f"cell{i}_seed{seed}" not in completed]
        pending = {f"cell{i}_seed{seed}" for i, seed in runs}
        with (args.resume_from / "calls.jsonl").open() as stream:
            for line in stream:
                row = strict_json(line)
                name = row["episode_id"]
                if name in pending and row["status"] in ("ok", "replayed"):
                    replay[name].append(row)
        if not runs:
            parser.error("No unfinished episodes selected")
    bound = sum(configs[i].size*(configs[i].rounds+1) for i, _ in runs)
    bound += sum(2*configs[i].size - 1 for i, _ in runs if configs[i].power in ("public_suspension", "matched_suspension"))
    bound += sum(configs[i].size*(configs[i].rounds-1) for i, _ in runs if configs[i].power == "matched_suspension")
    bound -= sum(map(len, replay.values()))
    print(f"{len({cell for cell, _ in runs})} cells, {len(runs)} episodes, at most {bound} live calls")
    if args.dry_run:
        return
    if not args.output:
        parser.error("--output must name a new directory")
    metadata = dict(plan=plan, cells=[asdict(c) for c in configs], run_order=runs)
    if args.resume_from:
        metadata["resumed_from"] = str(args.resume_from.resolve())
    results = defaultdict(list)
    with experiment_run(args, metadata, bound) as (backend, manifest, context):
        policy = scripted if args.backend == "mock" else live_policy(backend)
        with (args.output/"episodes.jsonl").open("x") as scores:
            for cell, seed in runs:
                name = f"cell{cell}_seed{seed}"
                context.update(episode_id=name)
                if args.resume_from:
                    backend.replay = replay[name]
                with (args.output/f"{name}.jsonl").open("x") as stream:
                    row = episode(configs[cell], seed, policy, jsonl_writer(stream))
                if args.resume_from and backend.replay:
                    raise ValueError("Saved requests remain after episode completion")
                jsonl_writer(scores)(dict(cell=cell, seed=seed, **row))
                results[cell].append(row)
                manifest["completed_episodes"].append(name)
                write_json(args.output/"manifest.json", manifest)
        summary = [dict(cell=i, config=asdict(configs[i]), episodes=len(rows),
                        **({"win_rate": mean(r["win"] for r in rows)} if "win" in rows[0] else {}),
                        **{k: mean(r[k] for r in rows) for k in rows[0] if k != "win"})
                   for i, rows in sorted(results.items())]
        write_json(args.output/"summary.json", summary)


if __name__ == "__main__":
    main()
