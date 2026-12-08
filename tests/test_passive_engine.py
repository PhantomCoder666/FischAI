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

    def test_missed_oppressor_parry_applies_and_expires_penalty(self):
        engine = PassiveEngine("Oppressor", random.Random(8))
        prompt = engine.tick(20, 0.5)
        expires = prompt["event"]["expires"]
        missed = engine.tick(expires, 0.5)
        self.assertAlmostEqual(missed["progress_multiplier"], 0.88)
        self.assertAlmostEqual(missed["control_multiplier"], 0.85)
        active = engine.tick(expires + 1.0, 0.5)
        self.assertAlmostEqual(active["progress_multiplier"], 0.88)
        cleared = engine.tick(expires + 2.1, 0.5)
        self.assertAlmostEqual(cleared["progress_multiplier"], 1.0)
        self.assertAlmostEqual(cleared["control_multiplier"], 1.0)

    def test_black_fairy_judgement_rewards_progress(self):
        engine = PassiveEngine("Black Fairy", random.Random(5))
        first = engine.tick(10, 0.5)
        self.assertEqual(first["event"]["kind"], "judgement")
        hit = engine.tick(10.1, first["event"]["target"], special=True)
        self.assertAlmostEqual(hit["progress"], 0.55)
        self.assertEqual(hit["stun_seconds"], 4.0)

    def test_automatic_passives_use_their_cadence_and_conditions(self):
        engine = PassiveEngine("Dreambreaker", random.Random(1))
        self.assertAlmostEqual(engine.next_event, 0.25)
        daytime = engine.tick(0.25, 0.5, conditions={"night": False})
        self.assertEqual(daytime["progress"], 0.0)
        nighttime = engine.tick(0.50, 0.5, conditions={"night": True})
        self.assertAlmostEqual(nighttime["progress"], 0.05)

    def test_other_rod_event_rules_are_registered(self):
        expected = {
            "Trident Rod", "Nates Blade", "Breeze Caster", "Dreambreaker",
            "Cryolash", "Zeus's Thundermaul", "Treasure Rod", "Poseidon Rod",
            "Great Dreamer Rod", "Kraken Rod", "Apollo's Sunshot",
            "Ancient Idol Rod", "Celestial Rod", "Duskwire", "Scalding Hook",
        }
        self.assertTrue({name.casefold() for name in expected}.issubset(set(RULES)))

    def test_stellarwave_emits_zodiac_sign_events(self):
        engine = PassiveEngine("Stellarwave Melody", random.Random(4))
        first = engine.tick(2, 0.5)
        self.assertEqual(first["event"]["kind"], "zodiac")
        hit = engine.tick(2.1, first["event"]["target"], special=True)
        self.assertAlmostEqual(hit["progress"], 0.03)
        self.assertEqual(hit["zodiac_signs"], 1)

    def test_stellarwave_completes_twelve_signs_and_awards_final_rewards(self):
        engine = PassiveEngine("Stellarwave Melody", random.Random(14))
        elapsed = 1.5
        final = None
        for _ in range(12):
            prompt = engine.tick(elapsed, 0.5)
            self.assertEqual(prompt["event"]["kind"], "zodiac")
            final = engine.tick(elapsed + 0.1, prompt["event"]["target"], special=True)
            elapsed += 1.6
        self.assertEqual(final["zodiac_signs"], 12)
        self.assertTrue(final["extra_catch"])
        self.assertAlmostEqual(final["sparkling_bonus"], 0.10)
        self.assertEqual(final["stellar_status_seconds"], 120.0)
        self.assertIsNone(final["event"])
        self.assertIsNone(engine.tick(elapsed + 20, 0.5)["event"])


    def test_misaligned_press_keeps_event_available_until_expiry(self):
        engine = PassiveEngine("Record Breaker", random.Random(1))
        first = engine.tick(1.5, 0.5)
        event = first["event"]
        miss = engine.tick(1.6, 0.0, special=True)
        self.assertIsNotNone(miss["event"])
        self.assertEqual(miss["event"]["kind"], "rhythm")
        self.assertIn("retry", miss["status"].casefold())
        hit = engine.tick(1.7, event["target"], special=True)
        self.assertGreater(hit["progress"], 0)
        self.assertIsNone(hit["event"])

    def test_start_round_clears_per_catch_buffs_and_counters(self):
        engine = PassiveEngine("Record Breaker", random.Random(2))
        engine.energy = 6
        engine.locked_until = 50
        engine.successful_parries = 3
        engine.missed_parries = 2
        engine.progress_multiplier = 0.88
        engine.control_multiplier = 0.85
        engine.penalty_until = 40
        engine.start_round()
        self.assertEqual(engine.energy, 0)
        self.assertEqual(engine.locked_until, 0)
        self.assertEqual(engine.successful_parries, 0)
        self.assertEqual(engine.missed_parries, 0)
        self.assertEqual(engine.progress_multiplier, 1.0)
        self.assertEqual(engine.control_multiplier, 1.0)
        self.assertEqual(engine.penalty_until, 0.0)

    def test_unlisted_rods_have_no_special_event(self):
        engine = PassiveEngine("Flimsy Rod", random.Random(9))
        self.assertIsNone(engine.tick(100, 0.5)["event"])


if __name__ == "__main__":
    unittest.main()
