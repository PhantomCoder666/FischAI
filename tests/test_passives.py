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
