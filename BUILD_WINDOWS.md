# FischAI Windows app

The Windows app is built by GitHub Actions from the `feature/real-screen-vision` branch. It bundles Python and the project's runtime dependencies, so the target PC does not need a separate Python installation.

## Download a build

1. Open the repository's **Actions** tab.
2. Select **Build FischAI for Windows**.
3. Open a successful run on the development branch.
4. Download the **FischAI-Windows** artifact and extract the ZIP.
5. Open the extracted `FischAI` folder and double-click `FischAI.exe`.

Keep the whole extracted folder together; the executable uses files in its accompanying `_internal` directory. Windows may show a SmartScreen warning because this experimental app is not code-signed. Only run a build you downloaded from this repository and trust.

## Live Learning 2.0 — Watch & Learn

1. Open Fisch on the same Windows PC.
2. Double-click `FischAI.exe`.
3. Drag a rectangle around the fishing minigame when the selection window appears, then press Enter.
4. Play Fisch normally. FischAI watches the selected rectangle and listens only for **left mouse button** down/up events that happen while the pointer is inside that rectangle.
5. A quick left click is saved as **TAP**. A sustained hold produces **HOLD** examples while the button is down, and a **RELEASE** example when the button comes up.
6. Press **Q** or Escape while the preview window is focused to stop.

It does not record keyboard input, right/middle mouse buttons, clicks outside the selected rectangle, or arbitrary typed text. It does not click, move the mouse, or otherwise control the game. The listener is used only to observe the left-button state. Keep the selected rectangle limited to the Fisch UI.

Learning data is stored locally in the current Windows user's `%LOCALAPPDATA%\\FischAI` folder, separate from the app folder. It persists between sessions on that PC. It is not uploaded to GitHub or sent anywhere by this app. To back it up, copy that folder. To reset learning, close FischAI and remove that folder.

## What the learning does — and does not do

The recorder associates visible screenshots with the mouse action occurring at that moment, then retrains a lightweight k-nearest-neighbour classifier after examples from at least two action types exist. This is automatic label collection, not proof that the classifier understands the fishing bar or knows the best action. Predictions remain experimental and can be wrong. It currently watches pixels in the selected rectangle; it does not yet identify Fisch's fish/bar/progress elements reliably, learn rod passives, or control the game.

## Troubleshooting

- If clicks are not recorded, make sure the mouse pointer is inside the selected rectangle when clicking and that Windows allows the app to observe mouse events.
- If Fisch runs with elevated privileges, run FischAI at the same privilege level.
- The preview must remain open during the session. Press Q or Escape with the preview focused to stop recording.
