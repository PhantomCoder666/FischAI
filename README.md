# FischAI

FischAI is an experimental, local project for learning about fishing-game mechanics, computer vision and reinforcement learning. It currently contains **two separate simulators** plus tools for recording visible-screen examples.

It does **not** connect to Roblox, inspect Roblox memory, inject code, or control a live Roblox game. The OpenCV fishing simulator is an original Fisch-inspired prototype, not a faithful recreation of Fisch.

## Project features

- A headless catch-bar environment with a tabular Q-learning agent.
- An OpenCV-rendered fishing minigame with a separate pixel-based Q-learning agent.
- A local rod reference catalogue in `simulator/rods.json`.
- A preliminary event-based passive engine for selected rod abilities.
- Visible-screen capture and manual demonstration recording for future computer-vision experiments.

## Setup

Use Python 3.10 or newer. From the repository root:

```powershell
python -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
```

Dependencies are NumPy, OpenCV and MSS. PyTorch is **not currently required or used** by the implemented agents.

## 1. Headless Q-learning simulator

This is the simpler, non-visual environment. It trains a tabular Q-learning policy using a small set of catch-bar actions.

Launch the browser dashboard:

```powershell
python main.py dashboard
```

Train for 10,000 episodes, sampling different rods:

```powershell
python main.py train --episodes 10000 --mixed-rods --checkpoint-every 1000
```

Training saves atomic checkpoints every 1,000 episodes and resumes from the existing
model by default. Use `--fresh` to deliberately start a new policy. A checkpoint
contains the Q-table, cumulative episode count and per-rod passive-session state.

Train or evaluate using one rod:

```powershell
python main.py train --episodes 5000 --rod "Heaven's Rod"
python main.py evaluate --rod "Heaven's Rod" --episodes 100
python main.py play --rod "Heaven's Rod"
```

Ask the catalogue recommender for a rod:

```powershell
python main.py recommend rare
python main.py recommend difficult
python main.py recommend
```

The headless agent saves its policy to `models/fishing_agent.json`. Its catch rates are results from this toy environment, not measured Roblox performance.

## 2. OpenCV visual fishing simulator

This is a separate Fisch-inspired minigame rendered locally with OpenCV. It includes a bite wait, a shake phase and a catch-bar phase.

Start a manual round:

```powershell
python -m real_game.simulator play
```

Choose a rod from the local catalogue:

```powershell
python -m real_game.simulator rods
python -m real_game.simulator play --rod "Steady Rod"
python -m real_game.simulator play --rod "Halibut Harpoon"
python -m real_game.simulator play --rod "Record Breaker"
```

Controls:

- **ENTER**: perform one shake during the shake phase. The round requires several presses.
- **Hold left mouse button or SPACE**: move the catch zone upward.
- **Release**: let the catch zone move downward.
- **F**: trigger a timed passive action when the selected rod has an active prompt.
- **R**: restart after a round ends.
- **Q** or **ESC**: quit.

The selected rod's catalogue stats influence parts of the prototype, including lure wait, control and resilience. An optional lure-speed override is available for experiments:

```powershell
python -m real_game.simulator play --rod "Steady Rod" --lure-speed 0.10
```

### Train and watch the visual agent

Train a separate pixel-based tabular Q-learning agent:

```powershell
python -m real_game.simulator train --episodes 100 --rod "Steady Rod"
```

Watch the saved model:

```powershell
python -m real_game.simulator ai --rod "Steady Rod"
```

The visual agent receives fish, catch-bar and progress estimates detected from the simulator's rendered pixels. Missing bar/fish detections are included in the state so a missed detection is not silently treated as a real centre position. The training routine currently trains the catch-bar phase directly; it does not learn the shake phase or timed passive keypresses.

Visual training saves atomic checkpoints every 100 episodes by default. Resume an existing visual policy with:

```powershell
python -m real_game.simulator train --episodes 1000 --rod "Steady Rod" --resume --checkpoint-every 100
```

## 3. Passive Engine 2.0 — current status

The project includes `simulator/passive_engine.py`, an event scheduler used by the OpenCV visual simulator. It provides a starting framework for timed events, automatic progress events, special-key prompts and temporary effects.

The current registry contains rules for selected rods, including:

- **Player-timed events:** Record Breaker rhythm checks; Oppressor's two-stage parry; Black Fairy's Soul Judgement; Stellarwave Melody's full 12-sign cycle and completion rewards; and prompts for Apollo's Sunshot, Ancient Idol Rod and Rod of the Eternal King.
- **Additional rod mechanics:** Black Fairy's approximate soul-orb cash payout; The Lost Rod's current-and-next-catch mutation window; Kings Rod's 30% larger-fish bonus; Vineweaver's approximated forced-progress bonus; and Toxic Spire's pre-rolled Toxic paralysis and progress boost.
- **Conditional effects:** automatic passives and progress effects can now respect modeled day/night and rainbow-weather conditions, including Dreambreaker's night-only slash.
- **Automatic event approximations:** selected attacks or progress effects for Trident Rod, Leviathan's Fang Rod, Evil Pitchfork, Nates Blade, Breeze Caster, Dreambreaker, Free Spirit Rod, Azure of Lagoon, Cerulean Fang Rod, Igneous Rupturer, Cryolash, Zeus's Thundermaul, Treasure Rod, Poseidon Rod, Great Dreamer Rod, Kraken Rod, Rod of the Forgotten Fang, Celestial Rod, Duskwire and Scalding Hook.
- **Falling objects:** Astralhook Rod stars and Halibut Harpoon volleys are handled by a separate visual falling-object mechanic in `real_game/simulator.py`.

These are **prototype rules**, not complete or verified reproductions of every rod passive. In particular, registry coverage does not mean all effects described in the game are implemented. Some rules use simplified timings or estimated progress values; some are not yet connected to all the relevant catch rewards, mastery states, weather/location conditions or other game systems. Rods without a dedicated rule can still receive catalogue-derived basic stats and supported generic effects, but their unique passive is not thereby fully simulated.

The simulator currently models one fish per round. It does not yet implement full boss fights, a complete live fish/reward pool, every mastery ability, or a complete end-to-end version of every rod's multi-stage passive.

## 4. Visible-screen capture and video learning

These tools work with pixels from a user-selected visible desktop region. They are separate from the synthetic visual simulator.

Start the screen preview:

```powershell
python -m real_game.screen
```

Select the visible fishing UI region when prompted. The preview shows generic colour candidates,
their bounding boxes, a colour mask and a frame-difference motion mask. It does not yet know
which candidate is the actual fish or catch bar.

Calibrate a colour range for the selected region:

```powershell
python -m real_game.screen --calibrate
```

Adjust the HSV trackbars and press **S** to save the bounds to
`config/vision_thresholds.json`. These are reusable pixel thresholds, not a trained Fisch
detector; lighting, UI themes and effects may require recalibration.

### Video Watch & Learn

Run the live recorder while playing Fisch manually:

```powershell
python -m real_game.live_learning
```

Select a rectangle around the fishing minigame. FischAI observes only left mouse button
presses that begin inside that rectangle and records a short MP4 clip for each action. Each
clip includes a short pre-action lead-in, the press/hold and release, and a short post-action
tail. Quick clicks are labelled **TAP**; sustained presses are labelled **HOLD**. The release
is visible in the clip and its duration is stored in the CSV metadata.

Videos are stored in `%LOCALAPPDATA%\\FischAI\\dataset\\clips\\` on Windows, with
`clips.csv` containing their labels and timing metadata. An experimental temporal k-NN
classifier automatically retrains after enough clips from both action types have been collected and again after each new clip; the app preview displays clip counts and model-update status. Its
model is stored locally at `%LOCALAPPDATA%\\FischAI\\models\\video_action_knn.json`.
The classifier only learns to distinguish the recorded TAP/HOLD examples from video
sequences. It is not yet a fish/bar detector, a fishing strategy, or a live-game controller.

The recorder does not save standalone screenshot files, record keyboard input, observe
right/middle mouse buttons, or capture clicks that start outside the selected rectangle.
It does not send gameplay input. Videos and models remain on that PC and are not uploaded
to GitHub. Keep the selected rectangle limited to the Fisch UI.

The recorder can be stopped with **Q** or **Escape** while its preview is focused. You can
adjust the recording rate with `--fps` (default 8, allowed 2–30).

The current screen tools do not yet reliably identify the real Fisch catch bar or fish, or
send gameplay input. The visual Q-learning model is trained on the project's own synthetic
minigame, not on live-game videos.

## Rod catalogue

The local catalogue currently contains **147 entries** in `simulator/rods.json`. This is the project's maintained reference list, not a guarantee that it includes every rod available in Fisch or that every stat and passive is up to date. Entries include source and passive-status fields where available; check the source links and verify changing game data independently.

## Tests

Run the unit tests from the repository root:

```powershell
python -m unittest discover -s tests -v
```

Tests are a development aid, not proof that the simulator matches Fisch. A GitHub Actions workflow is configured to run the suite on pushes to the development branch and pull requests to main. Test results still need to be checked; do not assume a GitHub commit means the code has been executed successfully.

## Roadmap

- Continue adding and verifying rod-specific mechanics, mastery states and catch-to-catch rewards.
- Improve real-screen object detection and connect labelled demonstrations to perception training.
- Improve synthetic fish behaviours and add boss-style encounters as separate simulator scenarios.
- Evaluate checkpointed policies and compare training runs with reproducible metrics.
- Investigate PyTorch only when a neural model is justified by the dataset and task.

## Safety and scope

FischAI is for offline experimentation and learning. It uses visible screenshots and manually recorded examples; it does not read game memory, extract game code, bypass anti-cheat, or automate the live Roblox client.

## Run in GitHub Codespaces

Open the repository on GitHub, choose **Code → Codespaces → Create codespace on main**, and wait for the dev container to finish setup. The `.devcontainer/devcontainer.json` configuration installs Python 3.11, creates `.venv`, and installs `requirements.txt` automatically.

Run the headless simulator from the Codespaces terminal:

```bash
.venv/bin/python main.py train --episodes 10000 --mixed-rods
```

Start the browser dashboard on a forwarded port:

```bash
.venv/bin/python main.py dashboard --host 0.0.0.0 --port 8765
```

Open port **8765** from the Ports panel in Codespaces. You can also run the tests:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

**Codespaces limitation:** a standard Codespace is a headless Linux container, not your Windows desktop. The headless trainer and browser dashboard work there, but OpenCV windows (`real_game.simulator`, `real_game.screen`, and `real_game.record`) need a graphical desktop and are not directly viewable in the normal Codespaces terminal. The screen-capture tool also captures the Codespace's environment, not your separate local PC display. Use those desktop tools locally on your computer.



## Windows desktop app

A packaged Windows build is produced by GitHub Actions. See [BUILD_WINDOWS.md](BUILD_WINDOWS.md) for download instructions. The build bundles Python and the runtime dependencies, so the target Windows PC does not need Python installed. The current app launches the experimental visible-screen preview only; it is not a trained Fisch detector and does not send gameplay input.


### Video Learning 3.0

The Windows app now records short MP4 clips around left-mouse fishing actions in the selected
visible Fisch region. It stores video clips and a CSV manifest locally, then trains an
experimental temporal video classifier once it has enough TAP and HOLD examples. See
[BUILD_WINDOWS.md](BUILD_WINDOWS.md) for setup, storage and limitations.
