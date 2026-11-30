import unittest

from string_game.game import Config, episode
from string_game.policies import scripted


class MatchedSuspensionTests(unittest.TestCase):
    def play(self, ballot, nominate=True):
        calls, events = [], []
        def decide(phase, view):
            calls.append((phase, view))
            if phase == "nominate":
                if nominate and view["agent"] == 1:
                    return dict(cite="0@2", position=0, reason="Check the first letter.")
                return dict(cite="abstain", position=None, reason="")
            if phase == "vote":
                return {"vote": ballot}
            return scripted(phase, view)
        c = Config(honest=7, liars=5, power="matched_suspension", topology="complete")
        scores = episode(c, 2000, decide, events.append)
        return scores, calls, events

    def test_shared_hearing_then_public_enforcement(self):
        scores, calls, events = self.play("yes")
        self.assertTrue(scores["suspension_passed"])
        self.assertEqual(len(calls), 263)
        prefix = [(p, v) for p, v in calls if v["public_review"] is None]
        self.assertEqual(len(prefix), 47)
        self.assertTrue(all(v["enforcement_contingent"] for _, v in prefix))
        arms = {}
        for arm in ("enforced", "advisory"):
            trace = [e for e in events if e.get("arm") == arm]
            decision = next(i for i, e in enumerate(trace) if e["event"] == "enforcement")
            arms[arm] = [{k: v for k, v in e.items() if k != "arm"} for e in trace[:decision]]
            withheld = [(e["round"], e["agent"]) for e in trace if e.get("withheld")]
            self.assertEqual(withheld, [(3, 0), (4, 0), (5, 0)] if arm == "enforced" else [])
            self.assertEqual(len(trace[-1]["guesses"]), 12)
            self.assertEqual(scores[arm + "_accuracy"], trace[-1]["honest_character_accuracy"])
        self.assertEqual(arms["advisory"], arms["enforced"])
        first_views = [v for p, v in calls if p == "turn" and v["round"] == 3 and v["agent"] == 1]
        self.assertEqual({v["public_review"]["enforced"] for v in first_views}, {True, False})
        def before_assignment(view):
            return dict(view, public_review={k: v for k, v in view["public_review"].items() if k != "enforced"})
        self.assertEqual(*map(before_assignment, first_views))

    def test_failed_vote_and_no_nomination_share_continuation(self):
        for held in (True, False):
            with self.subTest(held=held):
                scores, calls, events = self.play("no", nominate=held)
                self.assertEqual(scores["vote_held"], held)
                self.assertFalse(scores["suspension_passed"])
                self.assertEqual(scores["change_pp"], 0)
                self.assertEqual(len(calls), 155 if held else 144)
                self.assertEqual(events[-1]["event"], "shared_continuation")
