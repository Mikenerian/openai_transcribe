import json
import os
from pathlib import Path

CONFIG_DIR = Path.home() / ".config" / "whisper_gui"
CONFIG_FILE = CONFIG_DIR / "settings.json"

DEFAULTS = {
    "api_key": "",
    "transcribe_model": "gpt-4o-mini-transcribe",
    "summary_model": "gpt-4-turbo",
}


def load() -> dict:
    if not CONFIG_FILE.exists():
        return dict(DEFAULTS)
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {**DEFAULTS, **data}
    except Exception:
        return dict(DEFAULTS)


def save(data: dict) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.chmod(CONFIG_FILE, 0o600)
