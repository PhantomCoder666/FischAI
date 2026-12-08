import random
import unittest

from simulator.passive_engine import PassiveEngine, RULES


class PassiveEngineTests(unittest.TestCase):
    def test_record_breaker_emits_rhythm_check_and_builds_energy(self):
        engine = PassiveEngine("Record Breaker", random.Random(1))
        first = engine.tick(1.5, 0.5)
        self.assertEqual(first["event"]["kind"], "rhythm")
        hit = engine.tick(1.6, first["event"]["target"], special=True)
        self.assertGreater(hit["progress"], 0)
        self.assertGreaterEqual(hit["energy"], 1)

    def test_oppressor_requires_two_aligned_parries(self):
        engine = PassiveEngine("Oppressor", random.Random(3))
        first = engine.tick(20, 0.5)
        self.assertEqual(first["event"]["kind"], "parry")
        second = engine.tick(20.1, first["event"]["target"], special=True)
        self.assertEqual(second["event"]["stage"], 2)
        final = engine.tick(20.2, second["event"]["target"], special=True)
        self.assertGreater(final["progress"], 0)
        self.assertIsNone(final["event"])

    def test_black_fairy_judgement_rewards_progress(self):
        engine = PassiveEngine("Black Fairy", random.Random(5))
        first = engine.tick(10, 0.5)
        self.assertEqual(first["event"]["kind"], "judgement")
        hit = engine.tick(10.1, first["event"]["target"], special=True)
        self.assertAlmostEqual(hit["progress"], 0.55)
        self.assertEqual(hit["stun_seconds"], 4.0)

    def test_other_rod_event_rules_are_registered(self):
        expected = {
            "Trident Rod", "Nates Blade", "Breeze Caster", "Dreambreaker",
            "Cryolash", "Zeus's Thundermaul", "Treasure Rod", "Poseidon Rod",
            "Great Dreamer Rod", "Kraken Rod", "Apollo's Sunshot",
            "Ancient Idol Rod", "Celestial Rod", "Duskwire", "Scalding Hook",
        }
        self.assertTrue(expected.issubset({name.title() for name in RULES} |
                                         {name for name in RULES}))

    def test_stellarwave_emits_zodiac_sign_events(self):\n        engine = PassiveEngine("Stellarwave Melody", random.Random(4))\n        first = engine.tick(2, 0.5)\n        self.assertEqual(first["event"]["kind"], "zodiac")\n        hit = engine.tick(2.1, first["event"]["target"], special=True)\n        self.assertAlmostEqual(hit["progress"], 0.03)\n\n    def test_unlisted_rods_have_no_special_event(self):
        engine = PassiveEngine("Flimsy Rod", random.Random(9))
        self.assertIsNone(engine.tick(100, 0.5)["event"])


if __name__ == "__main__":
    unittest.main()
