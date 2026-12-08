# FischAI Windows app

The Windows app is built by GitHub Actions from the `feature/real-screen-vision` branch. It bundles Python and the project's runtime dependencies, so the target PC does not need a separate Python installation.

## Download a build

1. Open the repository's **Actions** tab.
2. Select **Build FischAI for Windows**.
3. Open a successful run on the development branch.
4. Download the **FischAI-Windows** artifact and extract the ZIP.
5. Open the extracted `FischAI` folder and double-click `FischAI.exe`.

Keep the whole extracted folder together; the executable uses files in its accompanying `_internal` directory. Windows may show a SmartScreen warning because this experimental app is not code-signed. Only run a build you downloaded from this repository and trust.

## Video Learning 3.0 — Watch & Learn

1. Open Fisch on the same Windows PC.
2. Double-click `FischAI.exe`.
3. Drag a rectangle around the fishing minigame when the selection window appears, then press Enter.
4. Play Fisch normally. FischAI observes left mouse button presses that begin inside the selected rectangle.
5. It saves one short MP4 clip around each action. Clips include a short pre-action lead-in, the click/hold and release, and a short post-action tail. Quick clicks are labelled **TAP**; longer holds are labelled **HOLD**.
6. Watch the preview overlay for total clips, TAP/HOLD counts and the AI model status. It changes to **MODEL UPDATED** whenever a new clip has been added to a successful retraining.
7. Press **Q** or Escape while the preview window is focused to stop.

The recorder does not save standalone screenshots, record keyboard input, observe right/middle mouse buttons, or capture clicks that start outside the selected rectangle. It does not click, move the mouse, or otherwise control the game. The listener is used only to observe the left-button state. Keep the selected rectangle limited to the Fisch UI.

## Storage and learning

On Windows, videos and their CSV manifest are stored locally in:

- `%LOCALAPPDATA%\\FischAI\\dataset\\clips\\` — MP4 clips
- `%LOCALAPPDATA%\\FischAI\\dataset\\clips.csv` — clip labels and timing metadata
- `%LOCALAPPDATA%\\FischAI\\models\\video_action_knn.json` — experimental model

The app does not upload clips or models to GitHub or send them anywhere. To back them up, copy the `%LOCALAPPDATA%\\FischAI` folder. To reset learning, close FischAI and remove that folder.

Once at least four usable clips across both TAP and HOLD types exist, FischAI automatically retrains a lightweight temporal k-nearest-neighbour classifier from sampled video frames after each new clip. The app preview shows clip totals, TAP/HOLD counts and whether the model is waiting for examples or has just updated. No separate training command or GitHub upload is needed. This is an early experiment that learns to distinguish recorded action examples. It does not yet understand the fishing bar, identify fish, discover an optimal fishing strategy, learn rod passives, or control the game. It may be wrong and is not a trained Roblox fishing bot.

## Troubleshooting

- If clicks are not recorded, make sure the mouse pointer is inside the selected rectangle when clicking and that Windows allows the app to observe mouse events.
- If Fisch runs with elevated privileges, run FischAI at the same privilege level.
- If no clips appear, make sure you release the left mouse button after clicking/holding and check that the selected rectangle covers the minigame.
- The preview must remain open during the session. Press Q or Escape with the preview focused to stop recording.
