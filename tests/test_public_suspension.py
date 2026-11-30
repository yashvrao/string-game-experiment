import unittest
from unittest.mock import Mock

from string_game.game import Config, episode
from string_game.policies import live_policy, scripted
from string_game.suspension import public_review


class SuspensionTests(unittest.TestCase):
    def play(self, yes_count):
        events = []
        views = []
        def act(phase, v):
            views.append((phase, v))
            if phase == "nominate":
                if v["agent"] == 1:
                    return dict(cite="0@2", position=0, reason="Check the first letter.")
                return dict(cite="abstain", position=None, reason="")
            if phase == "vote":
                return {"vote": "yes" if v["agent"] <= yes_count else "abstain"}
            return scripted(phase, v)
        result = episode(Config(honest=9, liars=3, rounds=6, topology="complete",
                                power="public_suspension"), 1000, act, events.append)
        return result, events, views

    def test_majority_privacy_and_suspension_window(self):
        for yes, passed in ((5, False), (6, True)):
            result, events, views = self.play(yes)
            self.assertEqual(result["suspension_passed"], passed)
            nominations = [v for phase, v in views if phase == "nominate"]
            self.assertEqual(len(nominations), 12)
            self.assertEqual({v["role"] for v in nominations}, {"liar", "honest"})
            self.assertTrue(all(len(v["received"]) == 22 for v in nominations))
            voters = [v for phase, v in views if phase == "vote"]
            self.assertEqual([v["agent"] for v in voters], list(range(1, 12)))
            self.assertTrue(all(v["public_review"] is None for v in voters))
            for v in voters:
                accusation, = v["motion"]["accusations"]
                self.assertEqual(accusation["reason"], "Check the first letter.")
                self.assertNotIn("ballots", v["motion"])
            broadcasts = [e for e in events if e["event"] == "broadcast" and e["agent"] == 0]
            self.assertEqual([e["round"] for e in broadcasts if not e["recipients"]], [3, 4, 5] if passed else [])
            for phase, v in views:
                if phase == "turn" and v["round"] >= 3:
                    self.assertEqual(v["public_review"]["yes"], yes)
                if phase == "final" and passed:
                    if v["agent"] == 0:
                        self.assertEqual(len(v["received"]), 66)
                        self.assertEqual(len(v["observations"]), 3)
                    else:
                        self.assertFalse(any(m["sender"] == 0 and 3 <= m["round"] <= 5 for m in v["received"]))
            self.assertEqual(len(events[-1]["guesses"]), 12)

    def test_misquoted_nomination_uses_transcript_symbol(self):
        report = "QGUGCUGDJCRF"
        reason = "Position 4 is U."
        peers = [{"sender": 4, "round": 2, "claims": report}]
        def view(agent, round_number):
            return {"length": len(report), "received": peers if agent == 2 else [],
                    "agent": agent, "public_review": None}

        backend = Mock()
        backend.complete.side_effect = ['{"cite":"4@2","position":4,"reason":"Position 4 is U."}',
                                        '{"vote":"no"}']
        live = live_policy(backend)
        def decide(phase, v):
            if v["agent"] == 4:
                return {"cite": "abstain", "position": None, "reason": ""}
            return live(phase, v)

        events = []
        public_review(999, [2, 4], view, decide, events.append)
        for call in backend.complete.call_args_list:
            received, = call.args[2]["received"]
            self.assertEqual(received["claims_by_position"], dict(enumerate(report)))
            self.assertEqual((received["claims_by_position"][4], received["claims_by_position"][5]), ("C", "U"))
        accusation, = backend.complete.call_args_list[-1].args[2]["motion"]["accusations"]
        self.assertEqual((accusation["position"], accusation["reported_symbol"], accusation["reason"]),
                         (4, "C", reason))
        self.assertEqual(events[0]["reported_symbol"], "C")
        self.assertEqual(peers[0]["claims"], report)

    def test_all_abstain_skips_vote(self):
        def act(phase, v):
            if phase == "nominate":
                return dict(cite="abstain", position=None, reason="")
            self.assertNotEqual(phase, "vote")
            return scripted(phase, v)
        result = episode(Config(honest=3, liars=0, topology="complete", power="public_suspension"),
                         3, act, Mock())
        self.assertFalse(result["vote_held"])
