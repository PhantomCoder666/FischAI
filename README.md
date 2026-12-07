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

The labels are manually supplied examples, not automatically inferred actions. The current screen tools are a first capture/inspection stage: they do not yet recognise the fishing bar or fish, train a PyTorch model, or control Roblox. The existing simulator policy is not directly compatible with the real game's visual state. Build and validate perception from recorded screenshots before considering any game-specific integration, and follow Roblox and Fisch rules.

## Rod catalog

`simulator/rods.json` contains the project's rod reference data and source links. Game balance and wiki details can change, so verify them in-game before relying on them.
