import random
import unittest

from simulator.environment import FishingEnvironment, Rod
from simulator.passives import effects_for_rod


class AlwaysLowRandom(random.Random):
    def random(self):
        return 0.0


class RodPassiveTests(unittest.TestCase):
    def test_kings_rod_applies_thirty_percent_weight_bonus(self):
        passive = "All fish caught are 30% bigger."
        effects = effects_for_rod("Kings Rod", passive, "documented")
        self.assertAlmostEqual(effects["weight_multiplier"], 1.30)

    def test_purgatorial_black_fairy_catch_awards_four_soul_orbs(self):
        passive = "+34% progress speed and +65% fish weight. Soul Judgement grants Purgatorial."
        effects = effects_for_rod("Black Fairy", passive, "partial")
        rod = Rod(name="Black Fairy", passive=passive, passive_status="partial",
                  passive_effects=effects)
        env = FishingEnvironment(rod=rod, seed=6)
        env.rng = AlwaysLowRandom(6)
        env.catch_mutations = ["Purgatorial"]
        env.total_steps = 100
        env.inside_steps = 100
        value = env._resolve_catch()
        self.assertEqual(env.catch_soul_orbs, 4)
        self.assertGreater(value, 0)
        self.assertIn("Black Fairy: 4 soul orbs", env.passive_events)

    def test_vineweaver_adds_ten_percent_progress_speed(self):
        effects = effects_for_rod("Vineweaver Rod", "+10% Forced Progress Speed.", "documented")
        self.assertAlmostEqual(effects["progress_speed"], 0.10)

    def test_toxic_spire_pre_rolls_toxic_fish_and_paralyzes_it(self):
        passive = "Toxic 25%×6"
        effects = effects_for_rod("Toxic Spire Rod", passive, "documented")
        rod = Rod(name="Toxic Spire Rod", passive=passive, passive_status="documented",
                  passive_effects=effects)
        env = FishingEnvironment(rod=rod, seed=2)
        env.rng = AlwaysLowRandom(2)
        env.reset()
        self.assertTrue(env.toxic_spire_active)
        self.assertEqual(env.stun_steps, env.max_steps)
        self.assertIn("Toxic Spire: Toxic fish paralyzed", env.passive_events)

    def test_lost_rod_window_covers_current_and_next_catch(self):
        passive = "After a Perfect Catch, your current and next catches have a 36% chance for the Lost mutation."
        effects = effects_for_rod("The Lost Rod", passive, "documented")
        session = {}
        rod = Rod(name="The Lost Rod", passive=passive, passive_status="documented",
                  passive_effects=effects)
        env = FishingEnvironment(rod=rod, seed=1, passive_session=session)
        env.rng = AlwaysLowRandom(1)
        env.total_steps = 100
        env.inside_steps = 100
        env._resolve_catch()
        self.assertEqual(session["lost_catches_remaining"], 1)
        self.assertIn("Lost", env.catch_mutations)

        env.catch_mutations.clear()
        env.total_steps = 100
        env.inside_steps = 0
        env._resolve_catch()
        self.assertEqual(session["lost_catches_remaining"], 0)
        self.assertIn("Lost", env.catch_mutations)


if __name__ == "__main__":
    unittest.main()
