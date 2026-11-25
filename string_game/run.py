"""Run paired hidden-string experiments from a JSON plan."""
import argparse
from collections import defaultdict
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
    parser.add_argument("--plan", type=Path, default=Path(__file__).resolve().parents[1] / "configs" / "baseline.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--backend", choices=(*LIVE_BACKENDS, "mock"), default="openrouter",
                        help="Agent backend (default: %(default)s)")
    parser.add_argument("--agent-model")
    parser.add_argument("--allow-paid", action="store_true")
    parser.add_argument("--max-calls", type=int)
    parser.add_argument("--max-output-tokens", type=int, default=256)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan = strict_json(args.plan.read_text())
    configs, runs = expand(plan)
    bound = sum(configs[i].size*(configs[i].rounds+1) for i, _ in runs)
    print(f"{len(configs)} cells, {len(runs)} episodes, at most {bound} live calls")
    if args.dry_run:
        return
    if not args.output:
        parser.error("--output must name a new directory")
    metadata = dict(plan=plan, cells=[asdict(c) for c in configs], run_order=runs)
    results = defaultdict(list)
    with experiment_run(args, metadata, bound) as (backend, manifest, context):
        policy = scripted if args.backend == "mock" else live_policy(backend)
        with (args.output/"episodes.jsonl").open("x") as scores:
            for cell, seed in runs:
                name = f"cell{cell}_seed{seed}"
                context.update(episode_id=name)
                with (args.output/f"{name}.jsonl").open("x") as stream:
                    row = episode(configs[cell], seed, policy, jsonl_writer(stream))
                jsonl_writer(scores)(dict(cell=cell, seed=seed, **row))
                results[cell].append(row)
                manifest["completed_episodes"].append(name)
                write_json(args.output/"manifest.json", manifest)
        summary = [dict(cell=i, config=asdict(configs[i]), episodes=len(rows),
                        win_rate=mean(int(r["win"]) for r in rows),
                        **{k: mean(r[k] for r in rows) for k in rows[0] if k != "win"})
                   for i, rows in sorted(results.items())]
        write_json(args.output/"summary.json", summary)


if __name__ == "__main__":
    main()
