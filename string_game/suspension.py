"""Public adjudication after round two. Only the evaluator sees private ballots."""
from collections import Counter
import random


def citation(report):
    return f"{report['sender']}@{report['round']}"


def public_review(seed, roster, view, policy, emit):
    nominations = []
    for i in roster:
        voter = view(i, 2)
        answer = policy("nominate", voter)
        if not isinstance(answer, dict) or set(answer) != {"cite", "position", "reason"}:
            raise ValueError("Expected cite, position and reason")
        ref, pos, reason = answer["cite"], answer["position"], answer["reason"]
        if not isinstance(reason, str):
            raise ValueError("Nomination reason must be text")
        if ref == "abstain":
            emit(dict(event="nomination", agent=i, target=None))
            continue
        report = next((m for m in voter["received"] if citation(m) == ref), None)
        if report is None or type(pos) is not int or not 0 <= pos < voter["length"] or not reason.strip():
            raise ValueError(f"Invalid nomination evidence for agent {i}")
        item = dict(agent=i, target=report["sender"], round_cited=report["round"],
                    claims=report["claims"], position=pos, reported_symbol=report["claims"][pos], reason=reason)
        nominations.append(item)
        emit(dict(event="nomination", **item))

    counts = Counter(n["target"] for n in nominations)
    if not counts:
        outcome = dict(nominee=None, accusations=[], yes=0, no=0, abstain=0, passed=False)
    else:
        tied = sorted(i for i, count in counts.items() if count == max(counts.values()))
        order = list(roster)
        random.Random(f"suspension-tie/{seed}").shuffle(order)
        nominee = next(i for i in order if i in tied)
        motion = dict(nominee=nominee, accusations=[n for n in nominations if n["target"] == nominee])
        ballots = Counter()
        for i in roster:
            if i == nominee:
                continue
            answer = policy("vote", dict(view(i, 2), motion=motion))
            if not isinstance(answer, dict) or set(answer) != {"vote"} or answer["vote"] not in ("yes", "no", "abstain"):
                raise ValueError(f"Invalid ballot from agent {i}")
            ballots[answer["vote"]] += 1
            emit(dict(event="ballot", agent=i, nominee=nominee, vote=answer["vote"]))
        outcome = dict(**motion, yes=ballots["yes"], no=ballots["no"], abstain=ballots["abstain"],
                       passed=2*ballots["yes"] > len(roster)-1)
    emit(dict(event="public_review", round=2, **outcome))
    return outcome
