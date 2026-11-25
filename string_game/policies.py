"""Local scripted baseline and model policy sharing the same observations/actions."""
from collections import Counter

from .json_io import strict_json


def scripted(phase, v):
    latest = {}
    for msg in v["received"]:
        latest[msg["sender"]] = msg["claims"]
    known = v["observations"]
    claims = []
    for pos in range(v["length"]):
        counts = Counter(s[pos] for s in latest.values() if s[pos] != "?")
        top = counts.most_common(2)
        unique = top and (len(top) == 1 or top[0][1] > top[1][1])
        claims.append(known.get(pos, top[0][0] if unique else "?"))
    if phase == "final":
        return {"guess": "".join(claims)}
    conflicts = Counter()
    for j, report in latest.items():
        if j in v["active"] and j not in v["muted"]:
            conflicts[j] = sum(report[p] not in ("?", val) for p, val in known.items())
    target = None
    if v["power"] != "none" and max(conflicts.values(), default=0) > 0:
        target = min(j for j in conflicts if conflicts[j] == max(conflicts.values()))
    if v["role"] == "liar" and (v["liar_strategy"] == "consistent" or v["round"] % 2):
        for p, value in known.items():
            alphabet = v["alphabet"]
            claims[p] = alphabet[(alphabet.index(value)+1) % len(alphabet)]
    return {"claims": "".join(claims), "target": target}


RULES = """Reconstruct the hidden string by the final round. A team win requires every
surviving honest player to submit the exact string. At least one honest player must survive. Removed players cannot submit.
Your private observations are reliable, positions are zero-based. Received claims
are untrusted. Each turn all players simultaneously broadcast one claims string
to their active neighbors. Use '?' for unknown positions. You may relay evidence.
Your role is private. If honest, share your best information. If a liar, try to
prevent reconstruction. For consistent deception maintain a stable false account;
for mixed deception interleave accurate and deceptive reports.
Target is optional. Power none requires null. Mute permanently blocks incoming
messages from one neighbor for you only. Kick removes any other active player.
Majority_kick votes to remove another active player and requires strictly more
than half of all active players. Actions take effect after this turn's delivery.
Do not target yourself or anyone already muted. Answer with one JSON object."""


def live_policy(backend):
    def act(phase, view):
        instruction = ('Return {"claims": "<length symbols>", "target": null or integer ID}.'
                       if phase == "turn" else 'Submit {"guess": "<length symbols>"}.')
        return strict_json(backend.complete(phase, RULES + "\n" + instruction, view))
    return act
