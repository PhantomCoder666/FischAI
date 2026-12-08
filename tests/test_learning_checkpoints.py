import json
import tempfile
import unittest
from pathlib import Path

from real_game.simulator import ACTIONS, VisionQLearner, state_key
from simulator.agent import QLearningAgent


class LearningCheckpointTests(unittest.TestCase):
    def test_headless_agent_saves_and_loads_atomic_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agent.json"
            agent = QLearningAgent(seed=4)
            agent.q["sample"] = [1.0, 2.0, 3.0, 4.0, 5.0]
            agent.save(path, {"episodes": 25})
            loaded, metadata = QLearningAgent.load(path, seed=4)
            self.assertEqual(loaded.q["sample"], [1.0, 2.0, 3.0, 4.0, 5.0])
            self.assertEqual(metadata["episodes"], 25)
            self.assertFalse(path.with_name(path.name + ".tmp").exists())

    def test_visual_learner_migrates_format_one_states(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vision.json"
            path.write_text(json.dumps({
                "format": 1,
                "algorithm": "vision-tabular-q-learning",
                "episodes": 7,
                "actions": list(ACTIONS),
                "q": {"2,4": [0.25, 0.75]},
            }), encoding="utf-8")
            model, episodes = VisionQLearner.load(path, seed=3)
            self.assertEqual(episodes, 7)
            self.assertEqual(model.q["2,4,0,0,0"], [0.25, 0.75])

    def test_visual_state_records_missing_detections(self):
        observed = {
            "fish_y": 0.7, "bar_y": 0.5, "progress": 0.4,
            "bar_found": 0.0, "fish_found": 1.0, "shake_prompt": 0.0,
        }
        self.assertEqual(state_key(observed), "2,4,1,0,0")

    def test_visual_learner_saves_resumable_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vision.json"
            model = VisionQLearner(seed=5)
            model.q["0,5,0,0,0"] = [0.1, 0.9]
            model.save(path, 12)
            loaded, episodes = VisionQLearner.load(path, seed=5)
            self.assertEqual(episodes, 12)
            self.assertEqual(loaded.q["0,5,0,0,0"], [0.1, 0.9])
            self.assertFalse(path.with_name(path.name + ".tmp").exists())


if __name__ == "__main__":
    unittest.main()
