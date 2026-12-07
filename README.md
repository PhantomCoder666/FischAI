# FischAI headless simulator

A small local environment for experimenting with fishing policies without connecting to Roblox. The current environment is a toy catch-bar task, not an exact recreation of Fisch's private game mechanics.

## AI and training

Launch the live dashboard in one terminal, then open the shown local URL in your browser:

```powershell
python main.py dashboard
```

Choose a rod and press **Train selected** to train that rod, or press **Full train** to process every catalog rod one by one in index order. The episode field is episodes per rod for a full run, so total episodes equal that value times the number of catalog rods. One learned policy carries across rod changes. New runs resume from `models/fishing_agent.json` automatically; **Stop** saves the partial policy and training also checkpoints periodically. Command-line training also resumes by default; pass `--fresh` to intentionally start from scratch. The dashboard shows overall and per-rod progress, rolling catch rate and reward, explored states, and a live learning curve. Stop the dashboard with Ctrl+C.

You can train from the command line too:

```powershell
python main.py train --episodes 10000 --mixed-rods
python main.py evaluate --rod "Heaven's Rod" --episodes 100
python main.py play --rod "Heaven's Rod"
python main.py recommend rare
python main.py recommend difficult
```

`train` uses tabular Q-learning with five steering actions. It saves a reusable policy to `models/fishing_agent.json`. Training can use one rod (`--rod "Heaven's Rod"`) or randomize rods from the full catalog (`--mixed-rods`); the mixed run trains on the simulator's catch-bar task, not on the wiki text itself. Tune training length, seed, and learning parameters with `--episodes`, `--seed`, `--alpha`, and `--gamma`.

Rod passives are interpreted into simulator effects for mutation odds/multipliers, progress speed, timed progress, stabs/stuns, forced-progress ramps, weight/value bonuses, and conditional or catch-streak effects. The catalog includes Astralhook Rod and Halibut Harpoon. Astralhook's Falling Star and Enchanted Pool, and Halibut's mutations, weight bonus, and harpoon volleys, are simulated. The interpreter has at least one executable rule for 120 of the 132 documented passives; several rods still have clauses that need systems absent from this catch-bar task, including crates, bait, XP, fish-specific/bestiary pools, and extra minigames. Those clauses remain visible in the catalog instead of being guessed. Catch rarity/value tiers are synthetic training signals, not Fisch's real fish table or economy.

`evaluate` reports catch rate and average steps on deterministic seeds. `play` runs one episode with the saved policy. `recommend` selects a rod using simple simulator profiles (`rare` prioritizes luck; `difficult` prioritizes control and resilience) or accepts an exact catalog rod name. These recommendations currently use rod stats only; they do not infer species-specific bait, location, weather, or apply passives as game mechanics. Rod passive descriptions and citations remain available in the catalog.

`FishingEnvironment` can be stepped directly with any action in `[-1, 1]`; each observation includes fish/bar position and velocity, bar width, catch progress, and terminal status. A seed makes episodes reproducible.

## Rod catalog status

`simulator/rods.json` contains all 142 rod entries on the selected [Fisch Wiki rods index](https://rowikis.com/fisch/rods/) plus Astralhook Rod and Halibut Harpoon from current Fisch Wiki pages. Each record includes rod stats, a passive description, and source links. `passive_status` is `documented`, `none` (the wiki lists no passive), or `partial` (the wiki page is incomplete).

The catalog currently has 132 documented passive entries, 11 rods listed without a passive, and one partial entry: Bloomspire, whose passive changes with its upgrade variant and whose wiki page is a stub. A few passive details use linked secondary guides where a rod page omits the mechanics. The [Fisch Wiki Fandom passive category](https://fisch.fandom.com/wiki/Category:Fishing_Rods_with_passives) is included as a cross-reference; its coverage differs from the selected index. Wiki pages can change, so refresh source details before treating this as current game data.


## Experimental Roblox screen bridge

The headless simulator does not connect to the live game. An optional, experimental computer-vision bridge is provided as a separate prototype. It reads a user-selected screen rectangle with OpenCV and can hold/release the left mouse button based on the detected fish and bar positions. It does not inject code into Roblox, read game memory, or use private game remotes.

Install its optional dependencies in your existing Python environment:

```powershell
python -m pip install -r requirements-roblox.txt
```

Find the pixel coordinates of the minigame area on your screen, then start in **dry-run mode** (it only prints detections; it does not control the mouse):

```powershell
python roblox_bridge.py --x 500 --y 300 --width 600 --height 160
```

Replace those example coordinates with the actual minigame rectangle. The initial HSV color thresholds are generic placeholders and may need calibration for Fisch's current UI, display scaling, and graphics settings. Do not enable mouse control until the fish and bar detections are consistently correct. Once calibrated, `--enable-input` allows mouse hold/release:

```powershell
python roblox_bridge.py --x 500 --y 300 --width 600 --height 160 --enable-input
```

Stop with Ctrl+C; the bridge releases the mouse button on exit. Keep Roblox focused and test in a low-risk situation. This is not yet connected to the Q-learning policy, does not detect catches/boss fights, and has not been validated against a live Fisch session. Roblox/game rules may restrict automation, so check the game's rules before using it.
