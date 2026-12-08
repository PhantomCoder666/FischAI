import unittest

from real_game.simulator import FishingSim, detect_screen


class VisionSimulatorTests(unittest.TestCase):
    def test_rendered_frame_contains_detectable_bar_and_fish(self):
        env = FishingSim(seed=11)
        observation = detect_screen(env.render())
        self.assertEqual(observation["bar_found"], 1.0)
        self.assertEqual(observation["fish_found"], 1.0)
        self.assertGreaterEqual(observation["bar_y"], 0.0)
        self.assertLessEqual(observation["bar_y"], 1.0)
        self.assertGreaterEqual(observation["fish_y"], 0.0)
        self.assertLessEqual(observation["fish_y"], 1.0)

    def test_stun_duration_freezes_fish_for_multiple_frames(self):
        env = FishingSim(seed=12)
        env.phase = "FISHING"
        env.fish_y = 0.5
        env.fish_v = 0.03
        env.fish_stun_steps = 2
        start = env.fish_y

        env.step(0)
        self.assertEqual(env.fish_y, start)
        self.assertEqual(env.fish_stun_steps, 1)

        env.step(0)
        self.assertEqual(env.fish_y, start)
        self.assertEqual(env.fish_stun_steps, 0)


if __name__ == "__main__":
    unittest.main()
