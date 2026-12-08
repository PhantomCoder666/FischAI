# FischAI headless simulator

A local environment for experimenting with fishing policies without connecting to Roblox. The simulator is a toy catch-bar task, not an exact recreation of Fisch's game mechanics.

## AI and training

Launch the local dashboard:

```powershell
python main.py dashboard
```

Train and evaluate the simulator:

```powershell
python main.py train --episodes 10000 --mixed-rods
python main.py evaluate --rod "Heaven's Rod" --episodes 100
python main.py play --rod "Heaven's Rod"
python main.py recommend rare
python main.py recommend difficult
```

The simulator uses tabular Q-learning with five steering actions and saves its policy to `models/fishing_agent.json`. Its catch rates and rewards are simulator results, not measurements of performance in Roblox.

## Visible-screen tools (new)

FischAI now includes an OpenCV screen-analysis preview and a labelled demonstration recorder. These tools analyse pixels from a user-selected visible desktop region. They do not read Roblox memory or game files, inject code, or send gameplay input.

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Open Roblox Fisch, put the fishing minigame on screen, then start the live visual preview:

```powershell
python -m real_game.screen
```

Drag a rectangle around the fishing UI when prompted. The preview reports pixel changes in that region; press Q to close it.

To build a small dataset while you play manually:

```powershell
python -m real_game.record
```

Select the same UI region. While playing, focus the preview window and press **1** to label a frame HOLD, **2** for TAP, **3** for RELEASE, **S** to skip, or **Q** to stop. Images and labels are saved under `datasets/fisch_demos/` in `frames/` and `labels.csv`.

The labels are manually supplied examples, not automatically inferred actions. The live-screen preview and recorder still only capture visible pixels; they do not yet detect the live Roblox fishing bar, train a PyTorch model, or control Roblox. The separate synthetic simulator below has an OpenCV detector for its own rendered UI and a small Q-learning policy. Its policy is not yet compatible with real-game screenshots. Build and validate perception from recorded screenshots before considering any game-specific integration, and follow Roblox and Fisch rules.


## OpenCV visual fishing simulator (new)

This is a separate, local training prototype. It draws an original Fisch-inspired fishing minigame with a moving fish marker, a controllable catch zone, and a progress meter. It is deliberately labelled **Fisch-style**, not an exact recreation: the current movement and UI parameters are approximations that need comparison with real, permitted gameplay footage.

The key experiment is that the training agent receives positions detected from the rendered image by OpenCV, rather than the simulator's hidden state. It uses a small tabular Q-learning policy (not PyTorch yet).

Play the simulator yourself:

```powershell
python -m real_game.simulator play
```

The round now starts with a bite wait, followed by a shake phase. Press **ENTER** for each shake prompt; after the required presses, the catch-bar minigame begins. During fishing, hold the **left mouse button** or **SPACE** to move the catch zone upward; release it to move downward. Press **Q** to quit. Press **R** after a round ends to restart.

The visual simulator now loads rod stats and passive descriptors from `simulator/rods.json`. List the available catalog entries:

```powershell
python -m real_game.simulator rods
```

Choose a rod by its exact catalog name:

```powershell
python -m real_game.simulator play --rod "Steady Rod"
python -m real_game.simulator play --rod "Firefly Rod"
python -m real_game.simulator play --rod "Halibut Harpoon"
```

The selected rod's lure speed controls bite-wait time, control and resilience affect the catch-bar physics, and supported progress/mutation passives are applied in this prototype. Halibut Harpoon now spawns visible 15–35-harpoon volleys at the start and every five seconds; each harpoon intersecting the control bar adds 1% progress, and 15 hits activate its 1.7x weight bonus. Astralhook Rod now renders falling stars every 1.2–2.4 seconds; catching one with the control bar adds 15% progress. Stellarwave Melody's catalogue lure speed is corrected to 88%. An optional `--lure-speed 0.10` override remains available for experiments, but normally the rod's catalog value is used.

Train the vision-based policy for a chosen rod:

```powershell
python -m real_game.simulator train --episodes 100 --rod "Steady Rod"
```

Watch the trained policy (the AI detects the visible magenta shake prompt with OpenCV and presses Enter for each shake):

```powershell
python -m real_game.simulator ai --rod "Steady Rod"
python -m real_game.simulator ai --rod "Firefly Rod"
```

The model is saved to `models/vision_fishing_agent.json`. Increase difficulty with `--difficulty 1.5` when playing or watching the AI. Training is local and does not connect to Roblox or send game input.

### Current limitations

- The local rod catalogue currently has 144 entries (142 from the selected Fisch Wiki index plus Astralhook Rod and Halibut Harpoon). This is the full local catalogue wired into the visual simulator, not a guarantee that it includes every rod currently in Fisch. Public rod databases report different totals depending on whether limited, removed, and unobtainable rods are included; check each entry's source link before treating the data as definitive.
- The shake stage is a simplified prototype: it uses repeated Enter presses and a lure-stat-based bite wait, not verified timing or exact Fisch shake prompts.
- Not every passive can be faithfully represented in this visual minigame. Falling-event mechanics are currently implemented for Halibut Harpoon and Astralhook Rod; other event passives (including multi-stage minigames, boss encounters, weather-dependent effects, and unspecified projectile timings) still need dedicated rules. The visual simulator shows each selected rod's full passive description and does not pretend unsupported effects are active.
- This is a first visual prototype, not a frame-perfect Fisch replica.
- The current agent is tabular Q-learning over OpenCV-detected fish/bar/progress positions; it is not a neural network or PyTorch model.
- Boss challenge simulations, richer fish movement profiles, rod ability effects, and a CNN-based visual model are future stages.
- Transfer to real Fisch has not been demonstrated. It will require testing against visible gameplay screenshots and manually labelled examples.

## Rod catalog

`simulator/rods.json` contains the project's rod reference data and source links. Game balance and wiki details can change, so verify them in-game before relying on them.


## Passive Engine 2.0

The visual simulator has a shared event scheduler for timed rod abilities. The
current event registry covers:

- **Player-timed events:** Record Breaker rhythm checks and Flowstate energy; Stellarwave Melody Zodiac sign prompts;
  Oppressor's two-stage parry; Black Fairy's Soul Judgement; Apollo's Sunshot
  charge action; Ancient Idol state prompt; and Rod of the Eternal King's
  escort prompt.
- **Automatic attack/progress events:** Trident Rod, Leviathan's Fang Rod,
  Evil Pitchfork, Nates Blade, Breeze Caster, Dreambreaker, Free Spirit Rod,
  Azure of Lagoon, Cerulean Fang Rod, Igneous Rupturer, Cryolash, Zeus's
  Thundermaul, Treasure Rod, Poseidon Rod, Great Dreamer Rod, Kraken Rod,
  Rod of the Forgotten Fang, Celestial Rod, Duskwire, and Scalding Hook.
- **Existing visual events:** Astralhook falling stars and Halibut Harpoon
  volleys remain in the visual simulator's falling-object system.

Use **F** for player-timed prompts. Automatic events trigger without a keypress.
The existing catalogue parser also handles many ordinary mutation rolls,
weight bonuses, progress-speed modifiers, and other basic effects.

Example:

```powershell
python -m real_game.simulator play --rod "Record Breaker"
python -m real_game.simulator play --rod "Breeze Caster"
python -m real_game.simulator play --rod "Zeus's Thundermaul"
python -m real_game.simulator play --rod "Halibut Harpoon"
```

**Accuracy note:** this is broad simulator coverage, not a claim that every
Fisch rod passive is now an exact recreation. Some effects are approximations,
and complex mechanics still need work: Stellarwave Melody's complete 12-sign
wheel rewards and post-catch effects,
mastery-specific bonuses, some cross-catch counters and reward tables (including fully materializing extra fish), weather
and location conditions, extra-fish selection from the live pool, and
multi-stage boss encounters. The simulator is an offline Fisch-style model;
it does not connect to Roblox. Tests are in `tests/test_passive_engine.py`
and should be run locally with `python -m unittest discover -s tests`.
