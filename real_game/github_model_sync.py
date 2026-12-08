"""Optional GitHub sync for the compact learned model (never uploads recordings)."""
from __future__ import annotations

import base64
import hashlib
import json
import urllib.error
import urllib.request
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, simpledialog

import keyring

REPOSITORY = "PhantomCoder666/FischAI"
BRANCH = "fischai-model"
MODEL_PATH = "models/shared/video_action_knn.json"
SERVICE_NAME = "FischAI GitHub model sync"
TOKEN_ACCOUNT = "github-token"
API_ROOT = f"https://api.github.com/repos/{REPOSITORY}/contents/{MODEL_PATH}"


def _request(url: str, token: str, method: str = "GET", payload: dict | None = None):
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url, data=body, method=method,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "FischAI-model-sync",
            **({"Content-Type": "application/json"} if body is not None else {}),
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            raw = response.read()
            return json.loads(raw.decode("utf-8")) if raw else {}
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        if exc.code == 409:
            raise RuntimeError("GitHub model branch changed; retry the sync.") from exc
        if exc.code in (401, 403):
            raise RuntimeError("GitHub rejected the token. Check its repository Contents permission.") from exc
        raise RuntimeError(f"GitHub sync failed (HTTP {exc.code}).") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError("Could not reach GitHub. The local model is still saved.") from exc


def _get_token(prompt: bool) -> str | None:
    token = keyring.get_password(SERVICE_NAME, TOKEN_ACCOUNT)
    if token or not prompt:
        return token
    root = tk.Tk()
    root.withdraw()
    try:
        connect = messagebox.askyesno(
            "Connect FischAI to GitHub?",
            "FischAI can share its small learned model between computers.\n\n"
            "Only the model is uploaded. Your videos stay on this PC.\n\n"
            "You need a GitHub fine-grained personal access token with access to "
            "PhantomCoder666/FischAI and Contents: Read and write.\n\n"
            "Create one at GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens.\n\n"
            "Connect GitHub now? If you choose No, local learning still works.",
            parent=root,
        )
        if not connect:
            return None
        token = simpledialog.askstring(
            "GitHub token",
            "Paste your fine-grained token (it will be stored in Windows Credential Manager):",
            show="*",
            parent=root,
        )
        if not token:
            return None
        token = token.strip()
        # Validate token before storing it.
        _request("https://api.github.com/user", token)
        keyring.set_password(SERVICE_NAME, TOKEN_ACCOUNT, token)
        return token
    finally:
        root.destroy()


def _read_remote(token: str) -> tuple[dict | None, str | None]:
    result = _request(f"{API_ROOT}?ref={BRANCH}", token)
    if result is None:
        return None, None
    try:
        encoded = result["content"].replace("\n", "")
        payload = json.loads(base64.b64decode(encoded).decode("utf-8"))
    except (KeyError, ValueError, UnicodeDecodeError) as exc:
        raise RuntimeError("The GitHub model file is not valid JSON.") from exc
    return payload, result.get("sha")


def _merge_payloads(local: dict | None, remote: dict | None) -> dict | None:
    if not local:
        return remote
    if not remote:
        return local
    combined: dict[str, tuple[list[float], int]] = {}
    for source in (remote, local):
        samples = source.get("samples", [])
        targets = source.get("targets", [])
        for vector, target in zip(samples, targets):
            raw = json.dumps(vector, separators=(",", ":")).encode("utf-8")
            signature = hashlib.sha256(raw + bytes([int(target)])).hexdigest()
            combined[signature] = (vector, int(target))
    entries = list(combined.values())[-300:]
    if not entries:
        return local
    counts = {"TAP": 0, "HOLD": 0}
    for _, target in entries:
        counts["TAP" if target == 0 else "HOLD"] += 1
    merged = dict(local)
    merged.update({
        "format": 1,
        "algorithm": "temporal-video-knn-16x16",
        "labels": {"0": "TAP", "1": "HOLD"},
        "sample_count": len(entries),
        "neighbours": min(3, len(entries)),
        "feature_length": len(entries[0][0]),
        "class_counts": counts,
        "samples": [entry[0] for entry in entries],
        "targets": [entry[1] for entry in entries],
    })
    return merged


def sync_model(model_path: Path, *, prompt: bool = False) -> str:
    """Pull shared examples into the local model, then publish the merged model."""
    token = _get_token(prompt)
    if not token:
        return "GITHUB NOT CONNECTED - LOCAL ONLY"
    local = None
    if model_path.exists():
        try:
            local = json.loads(model_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            local = None
    remote, remote_sha = _read_remote(token)
    merged = _merge_payloads(local, remote)
    if merged is None:
        return "WAITING FOR FIRST TRAINING"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(json.dumps(merged), encoding="utf-8")
    if remote and merged == remote:
        return f"GITHUB SYNCED ({merged['sample_count']} EXAMPLES)"
    encoded = base64.b64encode(json.dumps(merged, separators=(",", ":")).encode("utf-8")).decode("ascii")
    payload = {
        "message": "Sync FischAI learned video model",
        "content": encoded,
        "branch": BRANCH,
    }
    if remote_sha:
        payload["sha"] = remote_sha
    try:
        _request(API_ROOT, token, method="PUT", payload=payload)
    except RuntimeError as exc:
        # A conflict can occur if another computer uploads at the same time.
        if "branch changed" not in str(exc):
            raise
        remote, remote_sha = _read_remote(token)
        merged = _merge_payloads(merged, remote)
        model_path.write_text(json.dumps(merged), encoding="utf-8")
        payload["content"] = base64.b64encode(
            json.dumps(merged, separators=(",", ":")).encode("utf-8")
        ).decode("ascii")
        if remote_sha:
            payload["sha"] = remote_sha
        _request(API_ROOT, token, method="PUT", payload=payload)
    return f"GITHUB SYNCED ({merged['sample_count']} EXAMPLES)"
