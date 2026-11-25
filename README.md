# Hidden-string game

Can a swarm reconstruct a secret when some witnesses deceive it, and when does a discretionary sanction cost more information than it saves?

## Repository layout

- `string_game/game.py` defines the observation windows, topology, round order, sanctions, and scoring.
- `string_game/policies.py` contains the scripted policy and live agent instructions.
- `string_game/run.py` expands experiment plans and runs episodes. The runtime, JSON writers, and live API clients live in the same package.
- `configs/baseline.json` and `configs/sanctions.json` define the paired baseline and sanctions sweep.
- `tests/` exercises the protocol and scoring. Generated output goes under `runs/` when using the commands below.

## Run from the repository root

```sh
python3 -m string_game.run --backend mock --output runs/string-baseline
python3 -m string_game.run --plan configs/sanctions.json --dry-run
python3 -m string_game.run --backend mock --plan configs/sanctions.json --output runs/string-sanctions
python3 -m unittest discover
```

OpenRouter is the default backend. Select `--backend mock` for deterministic offline runs. The baseline pairs 12 honest agents with 11 honest agents plus one liar at each of five seeds. The sanctions plan crosses liar count, overlap, graph, and power. Five seeds are a smoke test. Increase `episodes` for experimental estimates and compare differences in wins at matching seeds.

For OpenRouter, paste your key after `OPENROUTER_API_KEY=` in the repository-root `.env` file and save it. The runner loads it for live OpenRouter runs. An exported `OPENROUTER_API_KEY` takes precedence. Git ignores the file.

Preview the paired baseline with `python3 -m string_game.run --dry-run`. It contains 10 episodes, up to 1,320 calls. To launch it, substitute your chosen OpenRouter model ID and call budget below. A budget below 1,320 can stop the baseline partway through.

```sh
python3 -m string_game.run --agent-model 'PROVIDER/MODEL' \
  --allow-paid --max-calls CALL_BUDGET --output runs/openrouter-baseline
```

For direct Anthropic access select the Anthropic backend. Set `ANTHROPIC_API_KEY` in your shell and supply a model ID. For example, with a local plan containing one 12-agent, 10-round episode:

```sh
python3 -m string_game.run --plan path/to/one-episode.json --backend anthropic \
  --agent-model MODEL_ID --allow-paid --max-calls 132 --output runs/string-live
```

Run the same plan with `--dry-run` for the upper bound. Every active player makes one call per round plus one final call. The transport logs requests, usage, and responses. Invalid responses or exhausted budgets fail the run; completed episodes remain on disk. Use a new output directory for each run.

## Protocol

1. Sample a uniform secret over `alphabet` (default A–Z; set to `"0123456789"` for digits). Shuffle roles separately. Reusing a seed pairs secrets and nests liar assignments across fixed-size treatments.
2. Seat agents at integer IDs starting at zero. Agent i starts at position floor(i × length / population) and gets the next cyclic position every round until it exhausts its window. The window defaults to three; the remaining seven default rounds allow communication only. Windows and roles stay fixed across graph treatments. For unequal lengths and populations, positions can have unequal coverage or no witness. This also applies if rounds end before windows are exhausted.
3. Agents simultaneously broadcast a length-sized vector of claims to their current graph neighbors. Each position holds a symbol or `?` for unknown. Agents see private observations, past sent reports, sender-labeled received reports, and the public active roster. A relayed claim carries the immediate sender's identity. Information travels at most one edge per round. Ring order follows the clue order; the star center is agent 0.
4. Each player may choose one target or abstain per turn. Mute filters future incoming reports from the chosen neighbor only for the requester. Kick removes a target globally. Majority kick requires votes from strictly more than half of the active population, including players who abstain or lack power in the denominator. Both kick rules allow any active peer as a target. Simultaneous actions from agents removed that turn still count. Delivery precedes sanctions, old messages persist, and the graph never rewires.
5. After the final delivery and sanctions, survivors privately guess. A win requires exact guesses from every surviving honest agent and at least one honest survivor. Removing a struggling honest player can improve this metric. Read it alongside original_team_win (every initially honest player submitted correctly), honest_exact (fixed initial denominator), and honest_kicked.

## Plans and scores

Put fixed fields in `base` and arrays of alternatives in `grid`. Each Cartesian cell gets `episodes` independent episode seeds starting at `seed`. Use `total` plus `liars` to replace honest agents at fixed population, or `honest` plus `liars` to vary population. Other fields are `length`, `window`, `rounds`, `alphabet`, `topology` (ring, path, complete, star), `power` (none, mute, kick, majority_kick), `liar_powers` (boolean), and `liar_strategy` (consistent or mixed).

Scripted players privilege private observations, then take a unique plurality among the latest reports from each sender. Ties and missing evidence yield `?`. A liar shifts privately observed symbols by one alphabet position, on every turn for consistent deception or odd turns for mixed deception. A player with power targets the sender with the most direct contradictions against private observations. Forwarded errors and repeated echoes can therefore lead to false sanctions. Live players receive the role objective and choose their own claims and sanctions.

`summary.json` contains cell means. `episodes.jsonl` contains seed-level wins, original-team wins, fractions of the original honest population correct at string and character level, and counts kicked by role. Per-episode JSONL records the secret, roles, reveals, claims, actual recipients, sanction targets, removals, and final guesses for replay. Evaluator records stay outside agent prompts. `manifest.json` records settings, source hashes, completion status, and the live/scripted distinction.
