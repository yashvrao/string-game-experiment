"""Print paired no-sanction and public-suspension scores from completed pilot games."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def read_pairs(directory):
    pairs = defaultdict(dict)
    seen = set()
    while directory is not None:
        directory = directory.resolve()
        if directory in seen:
            raise ValueError("Cycle in pilot checkpoint history")
        seen.add(directory)
        manifest = json.loads((directory / "manifest.json").read_text())
        read_scores(directory, manifest, pairs)
        parent = manifest.get("resumed_from")
        directory = Path(parent) if parent else None
    return pairs


def read_scores(directory, manifest, pairs):
    for line in (directory / "episodes.jsonl").read_text().splitlines():
        score = json.loads(line)
        cell, seed = score["cell"], score["seed"]
        config = manifest["cells"][cell]
        arm = config["power"]
        if arm not in ("none", "public_suspension"):
            raise ValueError(f"Unexpected pilot arm: {arm}")
        with (directory / f"cell{cell}_seed{seed}.jsonl").open() as events:
            setup = json.loads(next(events))
            final = next(row for row in map(json.loads, events) if row["event"] == "final")
        secret = setup["secret"]
        liars = set(setup["liars"])
        counts = Counter()
        for agent, guess in final["guesses"].items():
            if int(agent) not in liars:
                for actual, reported in zip(secret, guess, strict=True):
                    if reported == "?":
                        counts["unknown"] += 1
                    elif reported == actual:
                        counts["correct"] += 1
                    else:
                        counts["wrong"] += 1
        total = config["honest"] * config["length"]
        if counts.total() != total or counts["correct"] != round(total * score["honest_character_accuracy"]):
            raise ValueError(f"Transcript and saved score disagree for cell {cell}, seed {seed}")
        pair = pairs[len(liars), seed]
        if arm in pair:
            raise ValueError(f"Duplicate {arm} arm for seed {seed}")
        pair[arm] = (counts, secret, liars)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print("Counts are correct / wrong / unknown final letters across honest agents.")
    print("liars  seed       no sanctions       suspension    accuracy change (pp)")
    for (liars, seed), pair in sorted(read_pairs(args.directory).items()):
        if len(pair) != 2:
            print(f"{liars:5} {seed:5}  incomplete pair")
            continue
        control, secret, roles = pair["none"]
        treatment, other_secret, other_roles = pair["public_suspension"]
        if (secret, roles) != (other_secret, other_roles):
            raise ValueError(f"Unmatched secret or roles for seed {seed}")
        columns = [" / ".join(str(c[k]) for k in ("correct", "wrong", "unknown"))
                   for c in (control, treatment)]
        delta = 100 * (treatment["correct"] - control["correct"]) / control.total()
        print(f"{liars:5} {seed:5} {columns[0]:>18} {columns[1]:>16} {delta:+10.2f}")


if __name__ == "__main__":
    main()
