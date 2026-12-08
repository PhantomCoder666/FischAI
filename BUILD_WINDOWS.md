# FischAI Windows app

The Windows app is built by GitHub Actions from the `feature/real-screen-vision` branch. It bundles Python and the project's runtime dependencies, so the target PC does not need a separate Python installation.

## Download a build

1. Open the repository's **Actions** tab.
2. Select **Build FischAI for Windows**.
3. Open a successful run on the development branch.
4. Download the **FischAI-Windows** artifact and extract the ZIP.
5. Open the extracted `FischAI` folder and double-click `FischAI.exe`.

Keep the whole extracted folder together; the executable uses files in its accompanying `_internal` directory. Windows may show a SmartScreen warning because this experimental app is not code-signed. Only run a build you downloaded from this repository and trust.

## What this build does

It launches the current visible-screen preview. The user selects a rectangle around the fishing UI; OpenCV then displays generic colour candidates and motion. This is an early screen-observation prototype, not a trained Fisch UI detector. It does not send gameplay input or automate Roblox.

The build is a Windows x64 app. The first run can take a little longer while Windows scans the bundled files.
