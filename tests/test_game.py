import unittest

from string_game.game import Config, episode
from string_game.policies import scripted
from string_game.run import expand


class GameTests(unittest.TestCase):
    def play(self, policy=scripted, **settings):
        events = []
        result = episode(Config(**settings), 7, policy, events.append)
        return result, events

    def test_timing_and_locality(self):
        views = []
        def record(phase, v):
            views.append((phase, v))
            return scripted(phase, v)
        result, _ = self.play(record, honest=12, liars=0)
        self.assertTrue(result["win"])
        for phase, v in views:
            self.assertNotIn("secret", v)
            self.assertNotIn("liars", v)
            self.assertEqual(len(v["observations"]), min(v["round"], 3))
            self.assertTrue(all(m["sender"] in v["neighbors"] for m in v["received"]))
            if phase == "turn":
                self.assertTrue(all(m["round"] < v["round"] for m in v["received"]))

    def test_power_resolution(self):
        for power, expected in (("kick", 1), ("mute", 0), ("majority_kick", 0)):
            def act(phase, v):
                a = scripted(phase, v)
                if phase == "turn":
                    a["target"] = 1 if v["agent"] == 0 and v["round"] == 1 else None
                return a
            result, events = self.play(act, honest=3, liars=0, length=3, power=power)
            self.assertEqual(result["honest_kicked"], expected)
            if expected:
                self.assertFalse(result["original_team_win"])
            msgs = [e for e in events if e["event"] == "broadcast" and e["agent"] == 1]
            self.assertEqual(msgs[0]["recipients"], [0, 2])
            if power == "mute":
                self.assertEqual(msgs[1]["recipients"], [2])

    def test_majority_and_pairing(self):
        def act(phase, v):
            a = scripted(phase, v)
            if phase == "turn":
                a["target"] = 0 if v["agent"] and v["round"] == 1 else None
            return a
        result, before = self.play(act, honest=3, liars=0, length=3, power="majority_kick")
        self.assertEqual(result["honest_kicked"], 1)
        _, after = self.play(honest=2, liars=1, length=3)
        self.assertEqual(before[0]["secret"], after[0]["secret"])
        configs, runs = expand({"base": {"total": 12}, "grid": {"liars": [0, 1]}, "episodes": 3})
        self.assertEqual([c.honest for c in configs], [12, 11])
        self.assertEqual(len(set(runs)), 6)
