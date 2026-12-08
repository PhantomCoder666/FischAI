import random
import unittest

from simulator.passive_engine import PassiveEngine


class PassiveEngineTests(unittest.TestCase):
    def test_record_breaker_emits_rhythm_check_and_builds_energy(self):
        engine = PassiveEngine("Record Breaker", random.Random(1))
        first = engine.tick(1.5, 0.5)
        self.assertEqual(first["event"]["kind"], "rhythm")
        target = first["event"]["target"]
        hit = engine.tick(1.6, target, special=True)
        self.assertGreater(hit["progress"], 0)
        self.assertGreaterEqual(hit["energy"], 1)

    def test_oppressor_requires_two_aligned_parries(self):
        engine = PassiveEngine("Oppressor", random.Random(3))
        first = engine.tick(20, 0.5)
        self.assertEqual(first["event"]["kind"], "parry")
        target = first["event"]["target"]
        second = engine.tick(20.1, target, special=True)
        self.assertIsNotNone(second["event"])
        self.assertEqual(second["event"]["parry_stage"], 2)
        target2 = second["event"]["target"]
        final = engine.tick(20.2, target2, special=True)
        self.assertGreater(final["progress"], 0)
        self.assertIsNone(final["event"])

    def test_black_fairy_judgement_rewards_progress(self):
        engine = PassiveEngine("Black Fairy", random.Random(5))
        first = engine.tick(10, 0.5)
        self.assertEqual(first["event"]["kind"], "judgement")
        hit = engine.tick(10.1, first["event"]["target"], special=True)
        self.assertAlmostEqual(hit["progress"], 0.55)
        self.assertEqual(hit["stun_seconds"], 4.0)


if __name__ == "__main__":
    unittest.main()
