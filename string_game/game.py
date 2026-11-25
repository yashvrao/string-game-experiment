"""Synchronous hidden-string environment. Policies see only their local view."""
from collections import Counter
from dataclasses import dataclass
import random
import string


@dataclass(frozen=True)
class Config:
    honest: int = 11
    liars: int = 1
    length: int = 12
    window: int = 3
    rounds: int = 10
    topology: str = "ring"
    power: str = "none"
    liar_powers: bool = False
    liar_strategy: str = "consistent"
    alphabet: str = string.ascii_uppercase

    def __post_init__(self):
        for k in ("honest", "liars", "length", "window", "rounds"):
            if type(getattr(self, k)) is not int or getattr(self, k) < int(k != "liars"):
                raise ValueError(f"Invalid {k}")
        if self.window > self.length:
            raise ValueError("window exceeds length")
        if self.topology not in ("ring", "complete", "star", "path"):
            raise ValueError("Unknown topology")
        if self.power not in ("none", "mute", "kick", "majority_kick"):
            raise ValueError("Unknown power")
        if type(self.liar_powers) is not bool or self.liar_strategy not in ("consistent", "mixed"):
            raise ValueError("Invalid liar configuration")
        if (not isinstance(self.alphabet, str) or len(set(self.alphabet)) != len(self.alphabet)
                or len(self.alphabet) < 2 or "?" in self.alphabet):
            raise ValueError("Use at least two distinct symbols, excluding '?'")

    @property
    def size(self):
        return self.honest + self.liars


def neighbors(c, i):
    ids = range(c.size)
    if c.topology == "complete":
        return set(ids) - {i}
    if c.topology == "star":
        return set(ids) - {0} if i == 0 else {0}
    if c.topology == "path":
        return {j for j in (i-1, i+1) if j in ids}
    return {(i-1) % c.size, (i+1) % c.size} - {i}


def check_symbols(value, c):
    if not isinstance(value, str) or len(value) != c.length or set(value) - set(c.alphabet + "?"):
        raise ValueError("Expected a full length string of alphabet symbols or '?'")


def episode(c, seed, policy, emit):
    rng = random.Random(f"secret/{seed}")
    secret = "".join(rng.choices(c.alphabet, k=c.length))
    ids = list(range(c.size))
    random.Random(f"roles/{seed}").shuffle(ids)
    liars = set(ids[:c.liars])
    active = set(ids)
    links = {i: neighbors(c, i) for i in ids}
    private = {i: {} for i in ids}
    history = {i: [] for i in ids}
    sent = {i: [] for i in ids}
    muted = {i: set() for i in ids}
    emit(dict(event="setup", seed=seed, secret=secret, liars=sorted(liars)))

    def view(i, r):
        return dict(agent=i, role="liar" if i in liars else "honest",
                    liar_strategy=c.liar_strategy if i in liars else None,
                    power=c.power if i not in liars or c.liar_powers else "none",
                    neighbors=sorted(links[i] & active), active=sorted(active),
                    muted=sorted(muted[i]), round=r, rounds=c.rounds, length=c.length,
                    alphabet=c.alphabet, observations=dict(private[i]),
                    sent=list(sent[i]), received=list(history[i]))

    for r in range(1, c.rounds+1):
        actions = {}
        for i in sorted(active):
            if r <= c.window:
                pos = (i*c.length//c.size + r-1) % c.length
                private[i][pos] = secret[pos]
                emit(dict(event="reveal", round=r, agent=i, position=pos, value=secret[pos]))
            v = view(i, r)
            action = policy("turn", v)
            if not isinstance(action, dict) or set(action) != {"claims", "target"}:
                raise ValueError("Expected claims and target")
            check_symbols(action["claims"], c)
            t = action["target"]
            if t is not None and (type(t) is not int or t == i or t not in active
                                  or (v["power"] == "mute" and t not in links[i])
                                  or v["power"] == "none" or t in muted[i]):
                raise ValueError(f"Invalid sanction target for agent {i}")
            actions[i] = action
        votes = Counter()
        for i, action in actions.items():
            sent[i].append(dict(round=r, **action))
            recipients = sorted(j for j in links[i] & active if i not in muted[j])
            for j in recipients:
                history[j].append(dict(round=r, sender=i, claims=action["claims"]))
            t = action["target"]
            if t is not None:
                votes[t] += 1
            emit(dict(event="broadcast", round=r, agent=i, recipients=recipients, **action))
        removed = []
        if c.power == "mute":
            for i, action in actions.items():
                if action["target"] is not None:
                    muted[i].add(action["target"])
        elif c.power in ("kick", "majority_kick"):
            removed = sorted(t for t, count in votes.items()
                             if c.power == "kick" or 2*count > len(active))
            active.difference_update(removed)
        emit(dict(event="resolution", round=r, removed=removed))
    guesses = {}
    for i in sorted(active):
        answer = policy("final", view(i, c.rounds))
        if not isinstance(answer, dict) or set(answer) != {"guess"}:
            raise ValueError("Expected guess")
        check_symbols(answer["guess"], c)
        guesses[i] = answer["guess"]
    honest = set(ids) - liars
    correct = sum(guesses.get(i) == secret for i in honest)
    hits = sum(a == b for i in honest for a, b in zip(guesses.get(i, ""), secret))
    survivors = honest & active
    result = dict(win=bool(survivors) and correct == len(survivors), original_team_win=correct == c.honest,
                  honest_exact=correct/c.honest,
                  honest_character_accuracy=hits/(c.honest*c.length),
                  honest_kicked=len(honest-active), liars_kicked=len(liars-active))
    emit(dict(event="final", guesses=guesses, **result))
    return result
