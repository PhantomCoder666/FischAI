# FischAI Windows app

The Windows app is built by GitHub Actions from the `feature/real-screen-vision` branch. It bundles Python and the project's runtime dependencies, so the target PC does not need a separate Python installation.

## Download a build

1. Open the repository's **Actions** tab.
2. Select **Build FischAI for Windows**.
3. Open a successful run on the development branch.
4. Download the **FischAI-Windows** artifact and extract the ZIP.
5. Open the extracted `FischAI` folder and double-click `FischAI.exe`.

Keep the whole extracted folder together; the executable uses files in its accompanying `_internal` directory. Windows may show a SmartScreen warning because this experimental app is not code-signed. Only run a build you downloaded from this repository and trust.

## Live Learning 1.0

1. Open Fisch on the same Windows PC.
2. Double-click `FischAI.exe`.
3. Drag a rectangle around the fishing minigame when the selection window appears, then press Enter.
4. Play normally. Focus the FischAI preview window when you want to label the current visible state:
   - `1` = HOLD
   - `2` = TAP
   - `3` = RELEASE
   - `S` = skip this frame
   - `Q` or Escape = quit
5. FischAI saves each labelled screenshot and automatically retrains its small k-nearest-neighbour model once examples from at least two different labels exist. The current prototype uses your labels as teaching signals; it does not infer the correct label by itself.

Learning data is stored locally in the current Windows user's `%LOCALAPPDATA%\\FischAI` folder, separate from the app folder. It persists between sessions on that PC. It is not uploaded to GitHub or sent anywhere by this app. To back it up, copy that folder. To reset learning, close FischAI and remove that folder.

## Current limitations and privacy

This is an early supervised-learning prototype. HOLD/TAP/RELEASE are generic action labels, not verified Fisch-specific events. The model is a simple visual nearest-neighbour baseline; predictions are experimental and may be wrong. The app captures only the rectangle selected by the user, and it never sends gameplay input, controls Roblox, or reads game memory. Keep the selected region limited to the Fisch UI.
