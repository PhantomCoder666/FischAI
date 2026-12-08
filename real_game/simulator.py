"""OpenCV-rendered Fisch-style fishing simulator and vision-only Q learner.

This is an original training environment inspired by the visible fishing-bar
interaction. It is not an exact copy of Fisch's proprietary implementation.
The agent receives only positions detected from rendered pixels.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT = 960, 600
TRACK = (390, 105, 570, 495)  # left, top, right, bottom
ACTIONS = ("RELEASE", "HOLD")


class FishingSim:
    def __init__(self, seed: int | None = None, difficulty: float = 1.0,
                 control: float = 0.22, resilience: float = 0.5,
                 lure_speed: float = 0.25):
        self.rng = random.Random(seed)
        self.difficulty = max(0.5, min(3.0, difficulty))
        self.control = max(0.08, min(0.48, control))
        self.resilience = max(0.0, min(1.0, resilience))
        # Lower lure speed means a longer wait before the bite prompt.
        self.lure_speed = max(0.05, min(1.0, lure_speed))
        self.reset()

    def reset(self):
        self.fish_y = self.rng.uniform(0.25, 0.75)
        self.fish_v = self.rng.uniform(-0.012, 0.012) * self.difficulty
        self.bar_y = 0.5
        self.bar_v = 0.0
        self.progress = 0.18
        self.steps = 0
        self.done = False
        self.caught = False
        self.last_inside = False
        self.phase = "WAITING"
        self.bite_timer = int(75 + (1.0 - self.lure_speed) * 255)
        self.shakes_required = self.rng.randint(3, 5)
        self.shakes_done = 0
        return self.observe_pixels()

    def step(self, action: int, enter: bool = False):
        if self.done:
            return self.observe_pixels(), 0.0, True
        if self.phase == "WAITING":
            self.bite_timer -= 1
            if self.bite_timer <= 0:
                self.phase = "SHAKE"
            return self.observe_pixels(), 0.0, False
        if self.phase == "SHAKE":
            if enter:
                self.shakes_done += 1
                if self.shakes_done >= self.shakes_required:
                    self.phase = "FISHING"
            return self.observe_pixels(), 0.0, False
        # Holding moves the control zone upward; releasing lets it drift down.
        target_accel = -0.0032 if action == 1 else 0.0022
        damping = 0.78 + self.resilience * 0.16
        self.bar_v = damping * self.bar_v + target_accel
        self.bar_y = float(np.clip(self.bar_y + self.bar_v, self.control / 2, 1 - self.control / 2))

        # Fish has momentum, occasional direction changes, and difficulty-scaled bursts.
        if self.rng.random() < 0.035 * self.difficulty:
            self.fish_v += self.rng.uniform(-0.025, 0.025) * self.difficulty
        self.fish_v += self.rng.uniform(-0.0018, 0.0018) * self.difficulty
        self.fish_v = float(np.clip(self.fish_v, -0.045 * self.difficulty, 0.045 * self.difficulty))
        self.fish_y += self.fish_v
        if self.fish_y < 0.035 or self.fish_y > 0.965:
            self.fish_y = float(np.clip(self.fish_y, 0.035, 0.965))
            self.fish_v *= -0.85

        inside = abs(self.fish_y - self.bar_y) <= self.control / 2 + 0.018
        self.last_inside = inside
        self.progress = float(np.clip(self.progress + (0.0065 if inside else -0.0045) * self.difficulty**0.15, 0, 1))
        self.steps += 1
        self.caught = self.progress >= 1.0
        self.done = self.caught or self.progress <= 0.0 or self.steps >= 1800
        reward = (0.008 if inside else -0.006) + (1.0 if self.caught else 0.0)
        return self.observe_pixels(), reward, self.done

    def render(self, title: str = "FischAI Training Simulator", hint: str = "") -> np.ndarray:
        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        frame[:] = (24, 29, 39)
        cv2.putText(frame, title, (36, 45), cv2.FONT_HERSHEY_DUPLEX, 0.9, (240, 244, 250), 2)
        if self.phase == "WAITING":
            cv2.putText(frame, "Waiting for a bite...", (340, 300),
                        cv2.FONT_HERSHEY_DUPLEX, 0.9, (120, 210, 245), 2)
            cv2.putText(frame, f"Lure speed: {self.lure_speed:.2f} (lower = longer wait)",
                        (300, 335), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 195, 210), 1)
        elif self.phase == "SHAKE":
            cv2.rectangle(frame, (265, 205), (695, 390), (35, 25, 45), -1)
            cv2.rectangle(frame, (265, 205), (695, 390), (255, 0, 255), 5)
            cv2.putText(frame, "SHAKE!", (390, 265), cv2.FONT_HERSHEY_DUPLEX,
                        1.25, (255, 100, 255), 3)
            cv2.putText(frame, "Press ENTER", (365, 315), cv2.FONT_HERSHEY_DUPLEX,
                        0.9, (245, 245, 245), 2)
            cv2.putText(frame, f"{self.shakes_done}/{self.shakes_required} presses",
                        (365, 355), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 220, 240), 2)
        else:
            cv2.putText(frame, "FISHING: hold mouse / SPACE to move up; release to move down",
                        (36, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (170, 184, 200), 1)

        left, top, right, bottom = TRACK
        cv2.rectangle(frame, (left, top), (right, bottom), (70, 82, 99), 2)
        cv2.rectangle(frame, (left + 7, top + 7), (right - 7, bottom - 7), (35, 41, 54), -1)

        # Control zone (cyan) and fish marker (yellow) are intentionally
        # high-contrast so the OpenCV detector can locate them.
        track_h = bottom - top - 14
        bar_h = int(track_h * self.control)
        bar_center = top + 7 + int(self.bar_y * track_h)
        bar_top = max(top + 7, min(bottom - 7 - bar_h, bar_center - bar_h // 2))
        cv2.rectangle(frame, (left + 18, bar_top), (right - 18, bar_top + bar_h), (255, 220, 40), -1)

        fish_y = top + 7 + int(self.fish_y * track_h)
        cv2.circle(frame, ((left + right) // 2, fish_y), 13, (0, 220, 255), -1)
        cv2.circle(frame, ((left + right) // 2, fish_y), 13, (255, 255, 255), 2)

        # Progress meter.
        px, py, pw, ph = 650, 155, 34, 300
        cv2.rectangle(frame, (px, py), (px + pw, py + ph), (100, 110, 125), 2)
        fill_h = int((ph - 4) * self.progress)
        cv2.rectangle(frame, (px + 2, py + ph - 2 - fill_h), (px + pw - 2, py + ph - 2),
                      (65, 210, 115), -1)
        cv2.putText(frame, f"{self.progress:.0%}", (px - 8, py - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 238, 245), 2)
        cv2.putText(frame, f"Difficulty {self.difficulty:.1f}x", (720, 225),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (190, 205, 220), 1)
        cv2.putText(frame, f"Control {self.control:.2f}", (720, 260),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (190, 205, 220), 1)
        if hint:
            cv2.putText(frame, hint, (36, 550), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (100, 230, 150), 2)
        if self.done:
            msg = "FISH CAUGHT!" if self.caught else "FISH ESCAPED"
            cv2.putText(frame, msg, (330, 525), cv2.FONT_HERSHEY_DUPLEX, 0.9,
                        (80, 230, 140) if self.caught else (80, 100, 245), 2)
        return frame

    def observe_pixels(self):
        return detect_screen(self.render())


def _largest_center(mask: np.ndarray):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 30:
        return None
    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        return None
    return moments["m01"] / moments["m00"]


def detect_screen(frame: np.ndarray) -> dict[str, float]:
    """Extract normalised fish/bar/progress positions from pixels only."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    left, top, right, bottom = TRACK
    roi = hsv[top:bottom, left:right]
    # Cyan bar and yellow fish are separated by hue and saturation.
    bar_mask = cv2.inRange(roi, np.array([80, 100, 100]), np.array([105, 255, 255]))
    fish_mask = cv2.inRange(roi, np.array([20, 120, 150]), np.array([35, 255, 255]))
    bar_y = _largest_center(bar_mask)
    fish_y = _largest_center(fish_mask)
    span = float(bottom - top - 14)
    # The shake prompt has a distinctive magenta border, detected from pixels.
    prompt_roi = frame[195:400, 255:705]
    shake_pixels = ((prompt_roi[:, :, 0] > 200) & (prompt_roi[:, :, 1] < 100) &
                    (prompt_roi[:, :, 2] > 200))
    shake_prompt = float(np.count_nonzero(shake_pixels) > 100)
    result = {
        "shake_prompt": shake_prompt,
        "bar_y": float(np.clip(((bar_y or span / 2) - 7) / span, 0, 1)),
        "fish_y": float(np.clip(((fish_y or span / 2) - 7) / span, 0, 1)),
        "bar_found": float(bar_y is not None),
        "fish_found": float(fish_y is not None),
        "progress": 0.0,
    }
    # Detect the green fill inside the progress meter.
    meter = frame[155:455, 650:684]
    green = cv2.inRange(meter, np.array([40, 150, 50]), np.array([100, 255, 180]))
    rows = np.where(np.count_nonzero(green, axis=1) > 5)[0]
    result["progress"] = float(len(rows) / 296.0)
    return result


def state_key(obs: dict[str, float]) -> str:
    error = int(np.clip(round((obs["fish_y"] - obs["bar_y"]) * 12), -12, 12))
    progress = min(9, int(obs["progress"] * 10))
    return f"{error},{progress}"


class VisionQLearner:
    """Tiny tabular policy whose state is derived from OpenCV detections."""
    def __init__(self, seed: int = 7):
        self.rng = random.Random(seed)
        self.q: dict[str, list[float]] = {}

    def values(self, key: str):
        return self.q.setdefault(key, [0.0, 0.0])

    def act(self, obs, epsilon=0.0):
        if self.rng.random() < epsilon:
            return self.rng.randrange(2)
        values = self.values(state_key(obs))
        return self.rng.choice([i for i, v in enumerate(values) if v == max(values)])

    def update(self, obs, action, reward, next_obs, done, alpha=0.12, gamma=0.96):
        old = self.values(state_key(obs))[action]
        future = 0.0 if done else max(self.values(state_key(next_obs)))
        self.values(state_key(obs))[action] = old + alpha * (reward + gamma * future - old)

    def save(self, path: Path, episodes: int):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"format": 1, "algorithm": "vision-tabular-q-learning",
                                    "episodes": episodes, "actions": list(ACTIONS),
                                    "q": self.q}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path):
        data = json.loads(path.read_text(encoding="utf-8"))
        model = cls()
        model.q = {k: list(v) for k, v in data["q"].items()}
        return model, int(data.get("episodes", 0))


def train(episodes: int, output: Path, seed: int = 7):
    model = VisionQLearner(seed)
    wins = 0
    for episode in range(1, episodes + 1):
        difficulty = random.Random(seed + episode).uniform(0.7, 1.8)
        env = FishingSim(seed=seed + episode, difficulty=difficulty)
        # Train the catch-bar policy separately; the visible shake prompt is
        # handled by the Enter action in play/AI mode.
        env.phase = "FISHING"
        obs = env.observe_pixels()
        epsilon = max(0.04, 1.0 - episode / max(1, episodes))
        while not env.done:
            action = model.act(obs, epsilon)
            next_obs, reward, done = env.step(action)
            model.update(obs, action, reward, next_obs, done)
            obs = next_obs
        wins += int(env.caught)
        if episode % max(1, episodes // 10) == 0 or episode == episodes:
            print(f"episode {episode}/{episodes} | catch rate so far {wins / episode:.1%} | states {len(model.q)}")
    model.save(output, episodes)
    print(f"Saved vision-based policy: {output}")


def play(model_path: Path | None, difficulty: float, human: bool, lure_speed: float = 0.25):
    model = None
    if model_path and model_path.exists():
        model, _ = VisionQLearner.load(model_path)
    env = FishingSim(difficulty=difficulty, lure_speed=lure_speed)
    held = False
    ai_enter_cooldown = 0
    result_text = ""
    window = "FischAI - OpenCV fishing simulator"
    cv2.namedWindow(window)

    def mouse(event, x, y, flags, param):
        nonlocal held
        if event == cv2.EVENT_LBUTTONDOWN:
            held = True
        elif event == cv2.EVENT_LBUTTONUP:
            held = False
    cv2.setMouseCallback(window, mouse)

    while True:
        frame = env.render(hint=result_text)
        cv2.imshow(window, frame)
        key = cv2.waitKey(16) & 0xFF
        if key in (ord("q"), 27):
            break
        if env.done:
            if key == ord("r"):
                env.reset()
                result_text = "New round!"
            continue
        pixels = detect_screen(frame)
        if ai_enter_cooldown > 0:
            ai_enter_cooldown -= 1
        if env.phase == "SHAKE":
            # Human mode requires a fresh Enter key press. The AI uses a short
            # cooldown so each detected prompt produces a distinct press.
            if human:
                enter = key in (10, 13)
            else:
                enter = pixels["shake_prompt"] > 0.5 and ai_enter_cooldown == 0
                if enter:
                    ai_enter_cooldown = 10
        else:
            enter = False
        if human:
            action = 1 if held or key == ord(" ") else 0
        elif model and env.phase == "FISHING":
            action = model.act(pixels)
        else:
            action = 0
        env.step(action, enter=enter)
        if env.done:
            result_text = "Caught! Press R for another round." if env.caught else "Escaped. Press R to retry."
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="OpenCV Fisch-style fishing simulator")
    sub = parser.add_subparsers(dest="command", required=True)
    p_train = sub.add_parser("train", help="train a policy using OpenCV-detected pixels")
    p_train.add_argument("--episodes", type=int, default=100)
    p_train.add_argument("--seed", type=int, default=7)
    p_train.add_argument("--model", type=Path, default=Path("models/vision_fishing_agent.json"))
    p_play = sub.add_parser("play", help="play the visual simulator yourself")
    p_play.add_argument("--difficulty", type=float, default=1.0)
    p_play.add_argument("--lure-speed", type=float, default=0.25,
                        help="0.05-1.0; lower values take longer to get a bite")
    p_ai = sub.add_parser("ai", help="watch a saved AI play")
    p_ai.add_argument("--model", type=Path, default=Path("models/vision_fishing_agent.json"))
    p_ai.add_argument("--difficulty", type=float, default=1.0)
    p_ai.add_argument("--lure-speed", type=float, default=0.25,
                      help="0.05-1.0; lower values take longer to get a bite")
    args = parser.parse_args()
    if args.command == "train":
        train(args.episodes, args.model, args.seed)
    elif args.command == "play":
        play(None, args.difficulty, True, args.lure_speed)
    else:
        play(args.model, args.difficulty, False, args.lure_speed)


if __name__ == "__main__":
    main()
