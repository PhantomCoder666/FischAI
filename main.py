"""Train and run an AI in the local headless fishing simulator."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from simulator.agent import QLearningAgent, choose_rod, evaluate
from simulator.catalog import find_rod, load_rods
from simulator.dashboard import serve
from simulator.environment import FishingEnvironment

MODEL_PATH = Path("models/fishing_agent.json")


def train(args: argparse.Namespace) -> None:
    if args.episodes < 1:
        raise ValueError("--episodes must be at least 1")
    if args.checkpoint_every < 1:
        raise ValueError("--checkpoint-every must be at least 1")
    if args.report_every < 1:
        raise ValueError("--report-every must be at least 1")

    previous_metadata = {}
    if args.model.exists() and not args.fresh:
        agent, previous_metadata = QLearningAgent.load(args.model, seed=args.seed)
        print(f"Resumed saved policy with {len(agent.q)} states.")
    else:
        agent = QLearningAgent(seed=args.seed)

    previous_episodes = int(previous_metadata.get("episodes", 0))
    rods = load_rods()
    passive_sessions = dict(previous_metadata.get("passive_sessions", {}))
    rng = random.Random(args.seed + previous_episodes)
    history: list[float] = []

    def checkpoint_metadata(completed_this_run: int) -> dict[str, object]:
        return {
            "episodes": previous_episodes + completed_this_run,
            "last_run_episodes": completed_this_run,
            "training_runs": int(previous_metadata.get("training_runs", 0)) + 1,
            "seed": args.seed,
            "mixed_rods": args.mixed_rods,
            "rod": "random catalog rods" if args.mixed_rods else args.rod,
            "environment": "toy catch-bar simulator",
            "passive_sessions": passive_sessions,
        }

    for episode in range(1, args.episodes + 1):
        global_episode = previous_episodes + episode
        rod = rng.choice(rods) if args.mixed_rods else find_rod(args.rod)
        epsilon = max(
            args.epsilon_min,
            1.0 - global_episode / max(1, previous_episodes + args.episodes)
            * (1.0 - args.epsilon_min),
        )
        env = FishingEnvironment(
            rod=rod,
            seed=args.seed + global_episode,
            passive_session=passive_sessions.setdefault(rod.name, {}),
        )
        history.append(agent.train_episode(env, epsilon, args.alpha, args.gamma))

        if episode % args.checkpoint_every == 0:
            agent.save(args.model, checkpoint_metadata(episode))
            print(f"Checkpoint saved at episode {global_episode} -> {args.model}")

        if episode % args.report_every == 0 or episode == args.episodes:
            recent = history[-args.report_every:]
            print(f"episode {global_episode} | avg reward {sum(recent)/len(recent):.3f} | "
                  f"states {len(agent.q)} | exploration {epsilon:.3f}")

    agent.save(args.model, checkpoint_metadata(args.episodes))
    print(f"Saved policy to {args.model}")


def main() -> None:
    parser = argparse.ArgumentParser(description="AI trainer for the local headless Fisch-style simulator")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train a tabular Q-learning policy")
    p_train.add_argument("--episodes", type=int, default=10000)
    p_train.add_argument("--seed", type=int, default=7)
    p_train.add_argument("--rod", default="Heaven's Rod")
    p_train.add_argument("--mixed-rods", action="store_true", help="train while randomizing among all catalog rods")
    p_train.add_argument("--alpha", type=float, default=0.15)
    p_train.add_argument("--gamma", type=float, default=0.95)
    p_train.add_argument("--epsilon-min", type=float, default=0.03)
    p_train.add_argument("--report-every", type=int, default=1000)
    p_train.add_argument("--checkpoint-every", type=int, default=1000,
                         help="save a resumable model checkpoint every N episodes")
    p_train.add_argument("--model", type=Path, default=MODEL_PATH)
    p_train.add_argument("--fresh", action="store_true", help="start without loading an existing policy")
    p_train.set_defaults(run=train)

    p_eval = sub.add_parser("evaluate", help="evaluate a saved policy on reproducible episodes")
    p_eval.add_argument("--model", type=Path, default=MODEL_PATH)
    p_eval.add_argument("--rod", default="Heaven's Rod")
    p_eval.add_argument("--episodes", type=int, default=100)
    p_eval.set_defaults(run=lambda a: print(f"{a.rod}: {evaluate(QLearningAgent.load(a.model)[0], find_rod(a.rod), a.episodes)}"))

    p_play = sub.add_parser("play", help="run one episode using a saved policy")
    p_play.add_argument("--model", type=Path, default=MODEL_PATH)
    p_play.add_argument("--rod", default="Heaven's Rod")
    p_play.add_argument("--seed", type=int, default=7)
    p_play.set_defaults(run=play)

    p_pick = sub.add_parser("recommend", help="choose a rod for a simple catch goal")
    p_pick.add_argument("target", nargs="?", default="any", help="any, rare, difficult, or an exact catalog rod name")
    p_pick.set_defaults(run=recommend)

    p_dashboard = sub.add_parser("dashboard", help="open the live browser training dashboard")
    p_dashboard.add_argument("--host", default="127.0.0.1")
    p_dashboard.add_argument("--port", type=int, default=8765)
    p_dashboard.set_defaults(run=lambda a: serve(a.host, a.port))

    args = parser.parse_args()
    args.run(args)


def play(args: argparse.Namespace) -> None:
    agent, metadata = QLearningAgent.load(args.model, seed=args.seed)
    rod = find_rod(args.rod)
    env = FishingEnvironment(rod=rod, seed=args.seed)
    obs = env.observe()
    while not obs["done"]:
        obs, _, _ = env.step(agent.ACTIONS[agent.act(obs)])
    result = "caught" if env.catch_completed else "timed out"
    print(f"Policy trained for {metadata.get('episodes', '?')} episodes | rod: {rod.name} | {result} "
          f"in {env.total_steps} steps | progress {env.catch_progress:.1%}")


def recommend(args: argparse.Namespace) -> None:
    rod = choose_rod(args.target)
    print(f"Recommended: {rod.name} | luck {rod.luck:g}, control {rod.control:g}, "
          f"resilience {rod.resilience:g}, lure speed {rod.lure_speed:g}")
    print(f"Passive ({rod.passive_status}): {rod.passive or 'none listed'}")
    print(f"Source: {rod.source_url}")


if __name__ == "__main__":
    main()
