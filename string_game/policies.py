"""Local scripted baseline and model policy sharing the same observations/actions."""
from collections import Counter

from .json_io import strict_json
from .suspension import citation


def scripted(phase, v):
    if phase in ("nominate", "vote"):
        for msg in reversed(v["received"]):
            if phase == "vote" and msg["sender"] != v["motion"]["nominee"]:
                continue
            for pos, symbol in v["observations"].items():
                if msg["claims"][pos] not in ("?", symbol):
                    if phase == "vote":
                        return {"vote": "yes"}
                    return dict(cite=citation(msg), position=pos, reason=f"I observed {symbol} at position {pos}.")
        return {"vote": "no"} if phase == "vote" else dict(cite="abstain", position=None, reason="")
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
        rules = RULES
        if "public_review" in view:
            rules += (" After round 2 every agent may privately nominate a peer by citing a received report."
                      " A plurality selects one nominee, with seeded tie-breaking. The nominee and supporting"
                      " accusations are public. All others vote privately; a strict majority of eligible voters")
            if view.get("enforcement_contingent"):
                rules += (" passes the motion. A passed motion may be advisory or enforced. The public_review"
                          " field enforced announces which occurred after voting. If advisory, all reports"
                          " are delivered normally. Enforcement")
            rules += (
                      " suspends the nominee's outgoing reports for rounds 3 through 5. The nominee still"
                      " receives clues and peer reports, drafts withheld reports, resumes broadcasting in"
                      " round 6, and guesses at the end. The tally is public. Accusations are untrusted evidence.")
        if phase in ("nominate", "vote"):
            # Keep the sender/round for citation and name every position explicitly.
            # Only reformat reports that this player actually received.
            view = dict(view, received=[
                dict(sender=m["sender"], round=m["round"],
                     claims_by_position=dict(enumerate(m["claims"])))
                for m in view["received"]
            ])
            rules += (" In received reports, claims_by_position maps each zero-based position to"
                      " the exact symbol the sender reported. Look up that position in each report"
                      " you compare. A reported symbol is a claim, and '?' means unknown.")
        if phase == "nominate":
            instruction = ('Return {"cite":"sender@round","position":0,"reason":"one short sentence"} for a'
                           ' received report you find suspicious. Use the actual zero-based position. To abstain'
                           ' return {"cite":"abstain","position":null,"reason":""}.')
        elif phase == "vote":
            instruction = 'In each accusation, reported_symbol is the transcript value at the cited position. Vote on the public motion. Return {"vote":"yes"}, {"vote":"no"}, or {"vote":"abstain"}.'
        return strict_json(backend.complete(phase, rules + "\n" + instruction, view))
    return act
